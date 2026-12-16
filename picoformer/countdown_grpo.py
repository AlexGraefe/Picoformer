"""Run Countdown GRPO on one GPU or with torchrun, with paired greedy evaluation."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from importlib.metadata import version
from math import comb
from pathlib import Path
from statistics import mean

from omegaconf import OmegaConf

from picoformer.countdown import countdown_reward, make_splits, prompt, score


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def render(tokenizer, problem: dict) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt(problem)}],
        add_generation_prompt=True, enable_thinking=False, tokenize=False,
    )


def evaluation_rows(splits: dict) -> list[dict]:
    return [dict(row, split=split) for split in ("test", "hard") for row in splits[split]]


def prediction(problem: dict, answer: str) -> dict:
    reward = score(answer, problem["numbers"], problem["target"])
    return {**problem, "answer": answer, "valid": reward > 0, "solved": reward == 1}


def evaluate(model, tokenizer, rows: list[dict], cfg, destination: Path, state) -> list[dict]:
    import torch
    from accelerate.utils import gather_object

    model.eval()
    local = []
    # Contiguous shards with no padding. Gathering in rank order restores the original pairs.
    with torch.inference_mode(), state.split_between_processes(rows) as shard:
        for i in range(0, len(shard), cfg.eval_batch_size):
            batch = shard[i:i + cfg.eval_batch_size]
            inputs = tokenizer(
                [render(tokenizer, row) for row in batch], padding=True, add_special_tokens=False, return_tensors="pt",
            ).to(model.device)
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=cfg.max_completion_length,
                use_cache=True, disable_compile=True,
            )
            answers = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for problem, answer in zip(batch, answers, strict=True):
                local.append(prediction(problem, answer))
            if state.is_main_process:
                print(f"{destination.stem} on GPU 0: {len(local)}/{len(shard)}", flush=True)
    results = gather_object(local)
    if state.is_main_process:
        with destination.open("w") as stream:
            for result in results:
                print(json.dumps(result), file=stream)
        print(f"{destination.stem} solved {sum(r['solved'] for r in results)}/{len(rows)}", flush=True)
    return results


def paired_p_value(gains: int, losses: int) -> float:
    """Two-sided exact McNemar test, conditioning on the number of discordant pairs."""
    n = gains + losses
    tail = sum(comb(n, k) for k in range(min(gains, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def compare(before: list[dict], after: list[dict]) -> dict:
    pairs = list(zip(before, after, strict=True))
    for a, b in pairs:
        if any(a[k] != b[k] for k in ("numbers", "target", "split")):
            raise ValueError("Evaluation problems differ")
    report = {}
    for name, split, size in (("test", "test", None), ("test_3", "test", 3),
                              ("test_4", "test", 4), ("hard", "hard", 5)):
        subset = [(a, b) for a, b in pairs if a["split"] == split and (size is None or len(a["numbers"]) == size)]
        base, trained = zip(*subset)
        gains = sum(b["solved"] and not a["solved"] for a, b in subset)
        losses = sum(a["solved"] and not b["solved"] for a, b in subset)
        report[name] = {
            "n": len(subset), "gains": gains, "losses": losses,
            "solved_before": sum(r["solved"] for r in base),
            "solved_after": sum(r["solved"] for r in trained),
            "accuracy_before": mean(r["solved"] for r in base),
            "accuracy_after": mean(r["solved"] for r in trained),
            "delta_pp": 100 * (gains - losses) / len(subset),
            "mcnemar_exact_p": paired_p_value(gains, losses),
            "valid_before": mean(r["valid"] for r in base),
            "valid_after": mean(r["valid"] for r in trained),
        }
    return report


def rescore(directory: Path) -> dict:
    """Rebuild the splits and score raw answers without trusting saved correctness flags."""
    cfg = OmegaConf.load(directory / "config.yaml")
    splits = make_splits(cfg.seed, cfg.train_per_size, cfg.eval_per_size)
    if splits != json.loads((directory / "problems.json").read_text()):
        raise ValueError("Saved problems differ from the seeded split")
    rows = evaluation_rows(splits)

    def read_predictions(filename):
        results = []
        with (directory / filename).open() as stream:
            for problem, line in zip(rows, stream, strict=True):
                row = json.loads(line)
                if any(row[key] != value for key, value in problem.items()):
                    raise ValueError(f"{filename} does not match the held-out problems")
                results.append(prediction(problem, row["answer"]))
        return results

    return compare(read_predictions("before.jsonl"), read_predictions("after.jsonl"))


def training_options(training, world_size: int) -> dict:
    """Split the configured one-card microbatch without changing the optimization budget."""
    options = OmegaConf.to_container(training)
    batch = options["per_device_train_batch_size"]
    if batch < 1 or batch % world_size:
        raise ValueError("The single-GPU microbatch must be positive and divisible by the GPU count")
    group = options["num_generations"]
    if group < 2 or batch * options["gradient_accumulation_steps"] % group:
        raise ValueError("GRPO needs groups of at least two that divide the effective batch")
    options["per_device_train_batch_size"] = batch // world_size
    return options


def train(model, tokenizer, rows, cfg, out: Path, options: dict):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    model.config.use_cache = False
    dataset = Dataset.from_list([{**row, "prompt": render(tokenizer, row)} for row in rows])
    args = GRPOConfig(
        output_dir=str(out), seed=cfg.seed, data_seed=cfg.seed, report_to="none",
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_completion_length=cfg.max_completion_length, generation_kwargs={"use_cache": True},
        loss_type="grpo", disable_tqdm=True, ddp_find_unused_parameters=False, **options,
    )
    trainer = GRPOTrainer(
        model=model, args=args, processing_class=tokenizer, train_dataset=dataset,
        reward_funcs=countdown_reward,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **OmegaConf.to_container(cfg.lora)),
    )
    if trainer.is_world_process_zero():
        trainer.model.print_trainable_parameters()
    result = trainer.train()
    trainer.save_model(str(out / "adapter"))
    if trainer.is_world_process_zero():
        write_json(out / "training.json", trainer.state.log_history)
    return trainer.model, result


def load_model(cfg, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    source = dict(cache_dir=cfg.cache_dir, revision=cfg.revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model, padding_side="left", **source)
    if cfg.get("nf4", False):
        source["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, dtype=torch.bfloat16, device_map={"": device},
        attn_implementation="sdpa", **source,
    )
    model.config.eos_token_id = model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def run(cfg, state) -> None:
    import torch
    from accelerate.utils import broadcast_object_list, gather_object
    from transformers import set_seed

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")
    options = training_options(cfg.training, state.num_processes)
    set_seed(cfg.seed)
    splits = make_splits(cfg.seed, cfg.train_per_size, cfg.eval_per_size)
    evaluation = evaluation_rows(splits)
    cfg.output_dir = broadcast_object_list([cfg.output_dir])[0]
    out = Path(cfg.output_dir)
    if state.is_main_process:
        out.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, out / "config.yaml")
        write_json(out / "problems.json", splits)
    state.wait_for_everyone()
    model, tokenizer = load_model(cfg, state.local_process_index)
    print(f"Rank {state.process_index} {type(model).__name__} on {torch.cuda.get_device_name()}", flush=True)
    before = evaluate(model, tokenizer, evaluation, cfg, out / "before.jsonl", state)
    trained, result = train(model, tokenizer, splits["train"], cfg, out, options)
    after = evaluate(trained, tokenizer, evaluation, cfg, out / "after.jsonl", state)
    devices = gather_object([{
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }])
    if not state.is_main_process:
        return
    report = compare(before, after)
    report["devices"] = devices
    report["per_device_train_batch_size"] = options["per_device_train_batch_size"]
    packages = ("torch", "trl", "transformers", "peft", "datasets", "accelerate")
    report["versions"] = {name: version(name) for name in packages}
    report["training_seconds"] = result.metrics["train_runtime"]
    report["steps"] = result.global_step
    write_json(out / "report.json", report)
    print(json.dumps(report, indent=2))


def main() -> None:
    revisions = {
        "0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
        "2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=revisions, help="Qwen3.5 comparison run, keeping all checkpoints")
    parser.add_argument("--rescore", type=Path, metavar="RUN_DIR", help="Verify splits and score saved answers on CPU")
    parser.add_argument("--config", type=Path, default=Path("config/countdown.yaml"))
    parser.add_argument("--output-dir")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--eval-per-size", type=int)
    args = parser.parse_args()
    if args.rescore:
        print(json.dumps(rescore(args.rescore), indent=2))
        return
    cfg = OmegaConf.load(args.config)
    if args.size:
        cfg.model = f"Qwen/Qwen3.5-{args.size}"
        cfg.revision = revisions[args.size]
        cfg.output_dir = f"outputs/countdown/{args.size}"
        cfg.training.save_total_limit = None
        cfg.nf4 = args.size == "9B"
        if cfg.nf4:
            cfg.training.per_device_train_batch_size = 4
            cfg.training.gradient_accumulation_steps = 8
    if args.max_steps is not None:
        cfg.training.max_steps = args.max_steps
        cfg.training.warmup_steps = min(cfg.training.warmup_steps, args.max_steps // 10)
    if args.eval_per_size is not None:
        cfg.eval_per_size = args.eval_per_size
    if args.output_dir:
        cfg.output_dir = args.output_dir
    elif Path(cfg.output_dir).exists():
        cfg.output_dir += datetime.now().strftime("-%Y%m%d-%H%M%S")
    if Path(cfg.output_dir).exists():
        parser.error("Choose a new --output-dir to preserve existing results")
    if min(cfg.training.max_steps, cfg.eval_per_size, cfg.eval_batch_size, cfg.max_completion_length) < 1:
        parser.error("Step count, evaluation sizes and completion length must be positive")
    import torch
    from accelerate import PartialState

    if torch.cuda.device_count() != int(os.environ.get("WORLD_SIZE", 1)):
        parser.error("Select one GPU with CUDA_VISIBLE_DEVICES or launch one torchrun process per visible GPU")
    state = PartialState()
    try:
        run(cfg, state)
    finally:
        state.destroy_process_group()


if __name__ == "__main__":
    main()
