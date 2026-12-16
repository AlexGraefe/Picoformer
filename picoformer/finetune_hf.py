"""(Q)LoRA chat SFT with Hugging Face transformers, PEFT, bitsandbytes and TRL.

Single GPU:  uv run python -m picoformer.finetune_hf --config config/finetune_qlora_qwen3_5_4b.yaml
Multi GPU:   uv run torchrun --nproc-per-node 2 -m picoformer.finetune_hf --config config/finetune_qlora_qwen3_5_4b.yaml

The final (lowest validation loss) adapter and tokenizer are saved to
``output_dir`` and can be loaded with ``vibe_chat.py <output_dir>``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from omegaconf import OmegaConf


def to_prompt_completion(row: dict) -> dict:
    """Convert single-turn user/assistant or multi-turn messages rows for TRL.

    The prompt is everything before the final assistant message, so the loss
    covers only that reply (TRL's completion_only_loss).
    """
    if "messages" in row and row["messages"] is not None:
        messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    elif "user" in row and "assistant" in row:
        messages = [{"role": "user", "content": row["user"]}, {"role": "assistant", "content": row["assistant"]}]
    else:
        raise ValueError("Rows need a messages list or user/assistant columns")
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("The final message of every row must be an assistant reply")
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def load_split(cfg, split: str, chat_template_kwargs: dict):
    from datasets import load_dataset

    data = cfg.dataset
    dataset = load_dataset(data.path, data.get("name"), split=split)
    dataset = dataset.map(to_prompt_completion, remove_columns=dataset.column_names)
    if chat_template_kwargs:
        dataset = dataset.add_column("chat_template_kwargs", [chat_template_kwargs] * len(dataset))
    return dataset


def build_model(cfg, local_rank: int):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {"dtype": torch.bfloat16, "attn_implementation": cfg.model.get("attn_implementation", "sdpa")}
    quantization = cfg.get("quantization")
    if quantization is not None:
        quantization = OmegaConf.to_container(quantization)
        if isinstance(quantization.get("bnb_4bit_compute_dtype"), str):
            quantization["bnb_4bit_compute_dtype"] = getattr(torch, quantization["bnb_4bit_compute_dtype"])
        kwargs["quantization_config"] = BitsAndBytesConfig(**quantization)
        # Each DDP rank keeps a full quantized copy on its own GPU.
        kwargs["device_map"] = {"": local_rank}
    model = AutoModelForCausalLM.from_pretrained(cfg.model.name, **kwargs)
    model.config.use_cache = False
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/finetune_qlora_qwen3_5_4b.yaml"))
    parser.add_argument("--max-steps", type=int, default=-1, help="Stop early (smoke tests); -1 trains all epochs")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)

    import torch
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    train = cfg.training
    per_step = train.micro_batch_size * world
    if train.batch_size % per_step:
        raise ValueError(f"training.batch_size must be divisible by micro_batch_size * world_size ({per_step})")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.get("tokenizer") or cfg.model.name)
    if not tokenizer.chat_template:
        raise ValueError("The tokenizer has no chat template")
    chat_template_kwargs = OmegaConf.to_container(cfg.get("chat_template_kwargs") or {})
    train_dataset = load_split(cfg, cfg.dataset.train_split, chat_template_kwargs)
    eval_dataset = (load_split(cfg, cfg.dataset.validation_split, chat_template_kwargs)
                    if cfg.dataset.get("validation_split") else None)

    lora = cfg.lora
    targets = lora.target_modules
    peft_config = LoraConfig(
        r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout, task_type="CAUSAL_LM",
        target_modules=targets if isinstance(targets, str) else list(targets),
    )
    output_dir = Path(cfg.output_dir)
    wandb = cfg.get("wandb")
    if wandb is not None:
        os.environ.setdefault("WANDB_PROJECT", wandb.project)
        if wandb.get("entity"):
            os.environ.setdefault("WANDB_ENTITY", wandb.entity)
    evaluate = eval_dataset is not None
    sft_config = SFTConfig(
        output_dir=str(output_dir),
        run_name=wandb.name if wandb is not None else None,
        report_to="wandb" if wandb is not None else "none",
        num_train_epochs=train.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=train.micro_batch_size,
        per_device_eval_batch_size=train.micro_batch_size,
        gradient_accumulation_steps=train.batch_size // per_step,
        learning_rate=train.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=train.warmup_steps,
        weight_decay=train.weight_decay,
        max_grad_norm=train.get("max_grad_norm", 1.0),
        optim="paged_adamw_8bit" if cfg.get("quantization") is not None else "adamw_torch",
        bf16=True,
        gradient_checkpointing=train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        max_length=cfg.dataset.max_length,
        completion_only_loss=True,
        eos_token=cfg.get("eos_token"),
        logging_steps=train.logging_steps,
        eval_strategy="steps" if evaluate else "no",
        eval_steps=train.eval_steps,
        save_strategy="steps",
        save_steps=train.eval_steps,
        save_total_limit=train.get("save_total_limit", 2),
        load_best_model_at_end=evaluate,
        metric_for_best_model="eval_loss" if evaluate else None,
        dataloader_num_workers=train.get("num_workers", 2),
        seed=train.seed,
    )
    trainer = SFTTrainer(
        model=build_model(cfg, local_rank), args=sft_config, train_dataset=train_dataset,
        eval_dataset=eval_dataset, processing_class=tokenizer, peft_config=peft_config,
    )
    if trainer.accelerator.is_main_process:
        trainer.model.print_trainable_parameters()
        print(f"Effective batch {train.batch_size} = {train.micro_batch_size}/GPU x {world} GPUs x "
              f"{sft_config.gradient_accumulation_steps} accumulation", flush=True)
    trainer.train(resume_from_checkpoint=cfg.get("resume_from_checkpoint"))
    # Adapter + tokenizer (with the chat EOS) at the top level for vibe_chat.py.
    trainer.save_model(str(output_dir))
    if evaluate and trainer.accelerator.is_main_process:
        print(f"Best checkpoint: {trainer.state.best_model_checkpoint} "
              f"(eval_loss={trainer.state.best_metric})", flush=True)
        print(f"Saved adapter to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
