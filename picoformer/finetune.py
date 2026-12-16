"""Generate a LoRA configuration and launch NeMo AutoModel SFT."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import tempfile

from omegaconf import DictConfig, OmegaConf

from picoformer.consolidate_checkpoint import consolidate_checkpoint, is_consolidated_model
from picoformer.sweep import automodel_command


HF_DATASET = "HuggingFaceTB/everyday-conversations-llama3.1-2k"
TRUMP_DATASET = "pookie3000/trump-interviews"
ENGINEERING_DATASET = "kd13/EngineeringConcepts-Instruct-v1"
DATASET_PRESETS = {
    HF_DATASET: {"train_split": "train_sft", "validation_split": "test_sft", "format": "chat"},
    TRUMP_DATASET: {"train_split": "train[:90%]", "validation_split": "train[90%:]", "format": "chat"},
    # Single-turn user/assistant columns; ChatDataset converts them to messages.
    ENGINEERING_DATASET: {"train_split": "train[:95%]", "validation_split": "train[95%:]", "format": "chat"},
}


def resolve_model_source(value: str) -> tuple[str, Path | None]:
    """Return the HF source and any NeMo checkpoint needing export, without writes."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("model.pretrained_model_name_or_path must be a Hub ID or model/checkpoint directory")
    path = Path(value).expanduser()
    if not path.exists():
        if path.is_absolute() or value.startswith((".", "~")):
            raise ValueError(f"Model/checkpoint directory does not exist: {path}")
        return value, None  # Hugging Face model ID.
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"Expected a model/checkpoint directory: {path}")
    # Keep support for ordinary HF PyTorch exports as well as safetensors.
    if is_consolidated_model(path) or (
        (path / "config.json").is_file()
        and ((path / "pytorch_model.bin").is_file() or (path / "pytorch_model.bin.index.json").is_file())
    ):
        return str(path), None

    # Accept the training checkpoint root or its raw model/ subdirectory.
    checkpoint = path.parent if (path / ".hf_metadata").is_dir() else path
    model_dir = checkpoint / "model"
    output = model_dir / "consolidated"
    if is_consolidated_model(output):
        return str(output), None
    if (model_dir / ".hf_metadata/fqn_to_file_index_mapping.json").is_file() and any(model_dir.glob("shard-*.safetensors")):
        return str(output), checkpoint
    raise ValueError(
        f"Unrecognized or incomplete model/checkpoint directory: {path}. Expected an HF model "
        "with config.json and weights, or a NeMo checkpoint with model/shard-*.safetensors "
        "and model/.hf_metadata/fqn_to_file_index_mapping.json."
    )


def _keys(section: dict, allowed: set[str], name: str) -> None:
    if not isinstance(section, dict):
        raise ValueError(f"{name} must be a mapping")
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} settings: {', '.join(sorted(unknown))}")


def _integer(value, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return float(value)


def _patterns(value, name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError(f"{name} must be a list of nonempty module names or wildcard patterns")
    # NeMo 0.5 passes full module paths to its matcher. Match leaf names in
    # nested layers as well as at the model root (e.g. q_proj and lm_head).
    result = []
    for pattern in value:
        result.append(pattern)
        if "." not in pattern and "*" not in pattern:
            result.append(f"*.{pattern}")
    return list(dict.fromkeys(result))


def build_automodel_config(cfg: DictConfig, nproc_per_node: int = 1) -> DictConfig:
    """Translate user settings without loading a model or downloading a dataset.

    NeMo derives the epoch length and cosine duration from the actual dataloader,
    including distributed sampling and gradient accumulation.
    """
    source = OmegaConf.to_container(cfg, resolve=True)
    _keys(source, {"model", "tokenizer", "dataset", "training", "lora", "checkpoint",
                   "checkpoint_every_steps", "validation_every_steps", "wandb"}, "top-level")
    for required in ("model", "dataset", "training", "lora"):
        if required not in source:
            raise ValueError(f"Missing {required} section")
    model = source["model"]
    _keys(model, {"pretrained_model_name_or_path", "torch_dtype", "attn_implementation", "force_hf"}, "model")
    model["pretrained_model_name_or_path"], _ = resolve_model_source(model.get("pretrained_model_name_or_path"))

    train = source["training"]
    _keys(train, {"batch_size", "micro_batch_size", "learning_rate", "epochs", "max_seq_length",
                  "warmup_steps", "min_lr_ratio", "weight_decay", "seed", "num_workers"}, "training")
    world = _integer(nproc_per_node, "--nproc-per-node")
    batch = _integer(train.get("batch_size"), "training.batch_size")
    micro = _integer(train.get("micro_batch_size", 1), "training.micro_batch_size")
    if batch % (micro * world):
        raise ValueError("training.batch_size must be divisible by micro_batch_size * --nproc-per-node")
    epochs = _integer(train.get("epochs"), "training.epochs")
    seq_length = _integer(train.get("max_seq_length", 1024), "training.max_seq_length", 2)
    lr = _number(train.get("learning_rate"), "training.learning_rate")
    if lr == 0:
        raise ValueError("training.learning_rate must be positive")
    floor = _number(train.get("min_lr_ratio", 0.0), "training.min_lr_ratio")
    if floor > 1:
        raise ValueError("training.min_lr_ratio must be between 0 and 1")
    warmup = train.get("warmup_steps")
    if warmup is not None:
        _integer(warmup, "training.warmup_steps", 0)
    workers = _integer(train.get("num_workers", 2), "training.num_workers", 0)

    lora = source["lora"]
    _keys(lora, {"rank", "alpha", "dropout", "target_modules", "exclude_modules", "use_dora"}, "lora")
    rank = _integer(lora.get("rank", 16), "lora.rank")
    alpha = _integer(lora.get("alpha", 32), "lora.alpha")
    dropout = _number(lora.get("dropout", 0.0), "lora.dropout")
    if dropout >= 1:
        raise ValueError("lora.dropout must be less than 1")
    targets = lora.get("target_modules", "all")
    excludes = _patterns(lora.get("exclude_modules", []), "lora.exclude_modules")
    all_linear = targets == "all"
    if not all_linear:
        targets = _patterns(targets, "lora.target_modules")
        if not targets or excludes:
            raise ValueError("Provide a nonempty target_modules list, or use target_modules: all with exclusions")
    use_dora = lora.get("use_dora", False)
    if not isinstance(use_dora, bool):
        raise ValueError("lora.use_dora must be a boolean")

    tokenizer = source.get("tokenizer", {})
    _keys(tokenizer, {"pretrained_model_name_or_path", "chat_template"}, "tokenizer")
    tokenizer["pretrained_model_name_or_path"] = (
        tokenizer.get("pretrained_model_name_or_path") or model["pretrained_model_name_or_path"]
    )
    if tokenizer.get("chat_template") is None:
        tokenizer.pop("chat_template", None)
    tokenizer["_target_"] = "transformers.AutoTokenizer.from_pretrained"

    data = source["dataset"]
    _keys(data, {"path", "name", "train_split", "validation_split", "validation_path", "format", "column_mapping"}, "dataset")
    if not isinstance(data.get("path"), str) or not data["path"].strip():
        raise ValueError("dataset.path must be a Hub dataset ID or local file/directory")
    mixed = data["path"] == "mixed"
    if mixed:
        if data.get("format", "chat") != "chat" or data.get("name") is not None:
            raise ValueError("The mixed dataset preset requires format: chat and name: null")
        data = {**data, "path": HF_DATASET}
    data = {**DATASET_PRESETS.get(data["path"], {}), **data}
    dataset = {
        "path_or_dataset_id": data["path"], "name": data.get("name"),
        "split": data.get("train_split", "train"), "tokenizer": tokenizer,
        "seq_length": seq_length, "padding": "do_not_pad", "truncation": True,
    }
    if data.get("format", "chat") == "chat":
        if data.get("column_mapping") is not None:
            raise ValueError("dataset.column_mapping is only used with format: instruction")
        dataset["_target_"] = "picoformer.datasets.chat.ChatDataset"
    elif data["format"] == "instruction":
        mapping = data.get("column_mapping")
        if not isinstance(mapping, dict) or "answer" not in mapping or not ({"question", "context"} & mapping.keys()):
            raise ValueError("dataset.column_mapping needs answer and question and/or context")
        _keys(mapping, {"question", "context", "answer"}, "dataset.column_mapping")
        if any(not isinstance(x, str) or not x for x in mapping.values()):
            raise ValueError("dataset.column_mapping values must be column names")
        dataset.update(
            _target_="nemo_automodel.components.datasets.llm.column_mapped_text_instruction_dataset.ColumnMappedTextInstructionDataset",
            column_mapping=mapping, answer_only_loss_mask=True, use_hf_chat_template=True,
        )
    else:
        raise ValueError("dataset.format must be chat or instruction")

    loader = {
        "_target_": "torchdata.stateful_dataloader.StatefulDataLoader",
        "batch_size": micro, "shuffle": True, "num_workers": workers, "pin_memory": True,
        "collate_fn": "nemo_automodel.components.datasets.utils.default_collater",
    }
    step = {"global_batch_size": batch, "local_batch_size": micro, "num_epochs": epochs}
    for source_key, target_key in (("checkpoint_every_steps", "ckpt_every_steps"),
                                   ("validation_every_steps", "val_every_steps")):
        interval = source.get(source_key)
        if interval is not None:
            step[target_key] = _integer(interval, source_key)
    result = {
        "recipe": "TrainFinetuneRecipeForNextTokenPrediction",
        "seed": _integer(train.get("seed", 42), "training.seed", 0),
        "model": {"_target_": "nemo_automodel.NeMoAutoModelForCausalLM.from_pretrained",
                  "use_sdpa_patching": False, **model},
        "dataset": dataset, "dataloader": loader,
        "packed_sequence": {"packed_sequence_size": 0},
        "step_scheduler": step,
        "peft": {
            "_target_": "nemo_automodel.components._peft.lora.PeftConfig",
            "dim": rank, "alpha": alpha, "dropout": dropout, "use_dora": use_dora,
            "match_all_linear": all_linear and not excludes,
            "target_modules": [] if all_linear else targets, "exclude_modules": excludes,
        },
        "optimizer": {"_target_": "torch.optim.AdamW", "lr": lr,
                      "weight_decay": _number(train.get("weight_decay", 0.01), "training.weight_decay")},
        "lr_scheduler": {"lr_decay_style": "cosine", "lr_warmup_steps": warmup, "min_lr": lr * floor},
        "loss_fn": {"_target_": "nemo_automodel.components.loss.masked_ce.MaskedCrossEntropy"},
        "checkpoint": source.get("checkpoint", {"checkpoint_dir": "outputs/finetune_lora/checkpoints"}),
        "distributed": {"strategy": "fsdp2", "dp_size": world, "tp_size": 1, "cp_size": 1,
                        "sequence_parallel": False},
        "dist_env": {"backend": "nccl", "timeout_minutes": 10},
    }
    if data.get("validation_split") is not None:
        validation_path = data.get("validation_path") or data["path"]
        if validation_path == data["path"] and Path(validation_path).is_file() and Path(validation_path).suffix in {".json", ".jsonl", ".ndjson"}:
            raise ValueError("Local JSON train/validation need separate files: set dataset.validation_path, or disable validation")
        result["validation_dataset"] = {**dataset, "split": data["validation_split"],
                                        "path_or_dataset_id": validation_path}
        result["validation_dataloader"] = {**loader, "shuffle": False}
    if mixed:
        result["dataset"] = {
            **dataset, "_target_": "picoformer.datasets.chat.BalancedChatDataset",
            "secondary_path": TRUMP_DATASET, "secondary_split": "train",
            "seed": result["seed"],
        }
    if source.get("wandb") is not None:
        result["wandb"] = source["wandb"]
    return OmegaConf.create(result)


def prepare_fresh_run(cfg: DictConfig, source_config: Path, dry_run: bool) -> None:
    """Archive NeMo's auto-resume candidates and logs, retaining other files."""
    root = Path(cfg.checkpoint.checkpoint_dir).expanduser().resolve()
    if not root.exists():
        return
    entries = sorted({
        *root.glob("*step_*"),
        *root.glob("training.jsonl"),
        *root.glob("validation*.jsonl"),
        *(root / name for name in ("LATEST", "LATEST.txt", "LOWEST_VAL", "LOWEST_VAL.txt")
          if (root / name).exists() or (root / name).is_symlink()),
    })
    if not entries:
        return
    # Do not move inputs the new training process still needs to read.
    inputs = [source_config, Path(cfg.model.pretrained_model_name_or_path),
              Path(cfg.dataset.tokenizer.pretrained_model_name_or_path),
              Path(cfg.dataset.path_or_dataset_id)]
    if cfg.dataset.get("secondary_path") is not None:
        inputs.append(Path(cfg.dataset.secondary_path))
    if "validation_dataset" in cfg:
        inputs.append(Path(cfg.validation_dataset.path_or_dataset_id))
    for path in inputs:
        resolved = path.expanduser().resolve()
        if any(not entry.is_symlink() and resolved.is_relative_to(entry) for entry in entries):
            raise ValueError(f"--force-overwrite would move training input {path}; use a different checkpoint directory")
    if dry_run:
        print(f"Would archive {len(entries)} checkpoint/log entries from {root} before starting fresh", flush=True)
        return
    backup = Path(tempfile.mkdtemp(prefix=f"{root.name}.backup-", dir=root.parent))
    for entry in entries:
        entry.rename(backup / entry.name)
    print(f"Archived previous checkpoints and metrics to {backup}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/finetune_lora.yaml"))
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--model", help="Base model: Hub ID, NeMo pretraining checkpoint, or consolidated HF directory")
    parser.add_argument("--dataset", choices=["mixed", "hf", *DATASET_PRESETS],
                        help="Dataset preset: mixed (50:50 everyday conversations/Trump), hf, pookie3000/trump-interviews, "
                             f"or {ENGINEERING_DATASET}; overrides the YAML dataset section")
    parser.add_argument("--output-config", type=Path, help="Generated YAML path (default: checkpoint.checkpoint_dir/automodel.yaml)")
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume-from", type=Path, help="Resume a LoRA training checkpoint, including optimizer and scheduler")
    restart.add_argument("--force-overwrite", action="store_true",
                         help="Start fresh from the base model, archiving previous checkpoints and metrics instead of resuming")
    parser.add_argument("--dry-run", action="store_true", help="Write the resolved NeMo YAML without downloading, consolidating, or training")
    args = parser.parse_args()
    try:
        source = OmegaConf.load(args.config)
        if args.model is not None:
            source.model.pretrained_model_name_or_path = args.model
        if args.dataset is not None:
            source.dataset = {"path": HF_DATASET if args.dataset == "hf" else args.dataset}
        cfg = build_automodel_config(source, args.nproc_per_node)
        if args.force_overwrite:
            cfg.checkpoint.pop("restore_from", None)
        if args.resume_from is not None:
            checkpoint = args.resume_from.expanduser().resolve()
            if not checkpoint.is_dir():
                raise ValueError(f"Checkpoint directory does not exist: {checkpoint}")
            cfg.checkpoint.restore_from = str(checkpoint)
            cfg.checkpoint.enabled = True
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_config is None:
        args.output_config = Path(cfg.checkpoint.checkpoint_dir).expanduser() / "automodel.yaml"
    if args.config.resolve() == args.output_config.resolve():
        parser.error("--output-config must differ from the input --config")
    try:
        _, base_checkpoint = resolve_model_source(source.model.pretrained_model_name_or_path)
        if base_checkpoint is not None:
            if args.dry_run:
                print(f"Would consolidate NeMo checkpoint: {base_checkpoint} -> "
                      f"{cfg.model.pretrained_model_name_or_path}", flush=True)
            else:
                print(f"Consolidating NeMo checkpoint: {base_checkpoint}", flush=True)
                model_path = consolidate_checkpoint(base_checkpoint)
                if not is_consolidated_model(model_path):
                    raise RuntimeError(f"Consolidation did not produce a complete HF model: {model_path}")
                print(f"Base model: {model_path}", flush=True)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.force_overwrite:
        try:
            prepare_fresh_run(cfg, args.config, args.dry_run)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(OmegaConf.to_yaml(cfg, resolve=True))
    step = cfg.step_scheduler
    accumulation = step.global_batch_size // (step.local_batch_size * args.nproc_per_node)
    print(f"Generated AutoModel config: {args.output_config}", flush=True)
    print(f"Effective batch {step.global_batch_size} = {step.local_batch_size} samples/GPU "
          f"x {args.nproc_per_node} GPUs x {accumulation} accumulation steps; "
          f"{step.num_epochs} epochs, cosine LR {cfg.optimizer.lr} -> {cfg.lr_scheduler.min_lr}", flush=True)
    if not args.dry_run:
        command = automodel_command(args.output_config, args.nproc_per_node)
        print(f"Launching: {' '.join(command)}", flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
