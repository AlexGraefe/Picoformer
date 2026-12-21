"""Run Countdown GRPO on one GPU or with torchrun, with paired greedy evaluation."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from math import comb, isfinite
from pathlib import Path
from statistics import mean

from omegaconf import OmegaConf

from picoformer.countdown import countdown_reward, evaluate_expression, make_splits, prompt, score


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def render(tokenizer, problem: dict, enable_thinking=False, *, prompt_fn=prompt) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_fn(problem)}],
        add_generation_prompt=True, enable_thinking=enable_thinking, tokenize=False,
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
    splits = make_splits(cfg.seed, cfg.train_per_size, cfg.eval_per_size, cfg.get("train_max_numbers", (20, 20)))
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


def policy_mask(completion_ids, budget, end, closing_length, answer_tokens=None, thinking_weight=1.0):
    """Exclude forced tokens and optionally downweight reasoning relative to the final answer."""
    import torch

    mask = torch.ones_like(completion_ids)
    forced = ~(completion_ids[:, :budget] == end).any(dim=1)
    mask[forced, budget:budget + closing_length] = 0
    if answer_tokens is not None:
        first_end = (completion_ids == end).int().argmax(dim=1)
        positions = torch.arange(completion_ids.shape[1], device=mask.device)
        mask[~forced[:, None] & (positions > first_end[:, None] + answer_tokens)] = 0
    if thinking_weight != 1.0:
        if not 0 < thinking_weight <= 1:
            raise ValueError("thinking_weight must be in (0, 1]")
        before_close = (completion_ids == end).cumsum(dim=1) == 0
        mask = mask.float().masked_fill(before_close & (mask != 0), thinking_weight)
    return mask


_PAIR = re.compile(r"(?:^|[\n$,:;])\s*(\d{1,2})\s*([+*/-])\s*(\d{1,2})\s*=\s*(-?\d{1,4})(?=\s*(?:[$\n,;]|[.](?!\d)|$))")


def verified_pairs(trace, numbers):
    """Count distinct, true binary equations on available inputs in the reasoning."""
    available = Counter(numbers)
    seen = set()
    for lhs, op, rhs, result in _PAIR.findall(trace):
        a, b = int(lhs), int(rhs)
        if not available[a] or available[b] < 1 + (a == b):
            continue
        if lhs != str(a) or rhs != str(b):
            continue
        if evaluate_expression(lhs + op + rhs, [a, b]) == int(result):
            if op in "+*" and b < a:
                a, b = b, a
            seen.add((a, op, b))
    return len(seen)


def compactness(trace, ids):
    """Discount prose and repeated spans. Very short or empty traces get no bonus."""
    if len(ids) < 64:
        return 0.0
    windows = len(ids) - 11
    repeated = windows - len({tuple(ids[i:i + 12]) for i in range(windows)})
    words = len(re.findall(r"[a-zA-Z]+", trace))
    return max(0.0, 1 - (4 * words + 2 * repeated) / len(ids))


def efficiency_reward(rewards, completion_ids, end, budget, bonus, log_metric=None, *,
                      pair_bonus=0.0, compact_bonus=0.0, completions=None, numbers=None):
    """Reward saved reasoning tokens only on exact solutions, with a quarter-budget grace zone."""
    if not all(isfinite(b) and b >= 0 for b in (bonus, pair_bonus, compact_bonus)):
        raise ValueError("Efficiency bonus must be finite and nonnegative")
    lengths = [min(ids.index(end), budget) if end in ids else budget for ids in completion_ids]
    if log_metric is not None:
        log_metric("thinking_tokens", mean(lengths))
        log_metric("budget_hit_rate", mean(n == budget for n in lengths))
    shaped = []
    counts = []
    compact = []
    for i, (r, n) in enumerate(zip(rewards, lengths, strict=True)):
        if pair_bonus or compact_bonus:
            trace = completions[i].partition("</think>")[0]
            counts.append(verified_pairs(trace, numbers[i]))
            if compact_bonus:
                compact.append(compactness(trace, completion_ids[i][:n]))
        if r == 1:
            r += bonus * min(1.0, (budget - n) / (0.75 * budget))
            if pair_bonus:
                r += pair_bonus * min(1.0, 40 * counts[-1] / max(n, budget / 4))
            if compact_bonus and counts[-1]:
                r += compact_bonus * compact[-1]
        shaped.append(r)
    if counts and log_metric is not None:
        log_metric("verified_pairs", mean(counts))
    if compact and log_metric is not None:
        log_metric("compactness", mean(compact))
    return shaped


def train(model, tokenizer, rows, cfg, out: Path, options: dict):
    thinking = cfg.get("enable_thinking", False)
    budget = cfg.get("thinking_budget", 0) if thinking else 0
    end = tokenizer.convert_tokens_to_ids("</think>") if budget else None

    def reward(completions, numbers, target, **kwargs):
        rewards = countdown_reward(completions, numbers, target, thinking=thinking, **kwargs)
        if cfg.get("record_rollouts", False):
            group = options["num_generations"]
            with (out / "rollout_stats.jsonl").open("a") as stream:
                for i in range(0, len(rewards), group):
                    if any(numbers[j] != numbers[i] or target[j] != target[i] for j in range(i, i + group)):
                        raise ValueError("Expected one puzzle per rollout group")
                    print(json.dumps(dict(numbers=numbers[i], target=target[i], attempts=group,
                                          solved=rewards[i:i + group].count(1.0))), file=stream)
        if budget and any(k in cfg for k in ("efficiency_bonus", "pair_bonus", "compact_bonus")):
            return efficiency_reward(rewards, kwargs["completion_ids"], end, budget,
                                     cfg.get("efficiency_bonus", 0), kwargs.get("log_metric"),
                                     pair_bonus=cfg.get("pair_bonus", 0), compact_bonus=cfg.get("compact_bonus", 0),
                                     completions=completions, numbers=numbers)
        return rewards

    return train_policy(model, tokenizer, rows, cfg, out, options, prompt_fn=prompt,
                        reward=reward, thinking=thinking, budget=budget)


def train_policy(model, tokenizer, rows, cfg, out, options, *, prompt_fn, reward, thinking, budget):
    """Run LoRA GRPO with a task-specific prompt and deterministic reward."""
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from trl import GRPOConfig, GRPOTrainer

    model.config.use_cache = False
    closing = tokenizer.encode("\n</think>\n\n", add_special_tokens=False) if budget else []
    dataset = Dataset.from_list([
        {**row, "prompt": render(tokenizer, row, thinking, prompt_fn=prompt_fn)} for row in rows
    ])
    train_seed = cfg.get("train_seed", cfg.seed)
    args = GRPOConfig(
        output_dir=str(out), seed=train_seed, data_seed=train_seed, report_to="none",
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_completion_length=budget + len(closing) + cfg.max_completion_length, generation_kwargs={"use_cache": True},
        disable_tqdm=True, ddp_find_unused_parameters=False, **{"loss_type": "grpo", **options},
    )
    trainer_class = GRPOTrainer
    if budget and cfg.get("mask_forced_close", False):
        end = tokenizer.convert_tokens_to_ids("</think>")

        class BudgetTrainer(GRPOTrainer):
            def _generate_and_score_completions(self, inputs):
                batch = super()._generate_and_score_completions(inputs)
                # TRL's tool mask excludes externally supplied tokens from the loss.
                batch["tool_mask"] = policy_mask(batch["completion_ids"], budget, end, len(closing),
                                                 cfg.max_completion_length, cfg.get("thinking_weight", 1.0))
                return batch

        trainer_class = BudgetTrainer
    peft_config = None
    if cfg.get("initial_adapter"):
        model = PeftModel.from_pretrained(model, cfg.initial_adapter, is_trainable=True)
    else:
        peft_config = LoraConfig(task_type="CAUSAL_LM", **OmegaConf.to_container(cfg.lora))
    optimizer = None
    if cfg.get("muon", False):
        import torch

        matrices = [p for p in model.parameters() if p.requires_grad]
        if peft_config is not None or not matrices or any(p.ndim != 2 for p in matrices):
            raise ValueError("Muon mode expects an existing adapter with only trainable matrices")
        optimizer = torch.optim.Muon(matrices, lr=args.learning_rate, weight_decay=args.weight_decay,
                                     adjust_lr_fn="match_rms_adamw")
    trainer = trainer_class(
        model=model, args=args, processing_class=tokenizer, train_dataset=dataset,
        reward_funcs=reward,
        peft_config=peft_config,
        optimizers=(optimizer, None),
    )
    if trainer.is_world_process_zero():
        trainer.model.print_trainable_parameters()
    if budget:
        import torch
        from unittest.mock import patch

        generate = trainer.model.generate
        end = tokenizer.convert_tokens_to_ids("</think>")

        def generate_with_budget(*args, **kwargs):
            offset = kwargs["input_ids"].shape[1]

            def close_thinking(input_ids, scores):
                position = input_ids.shape[1] - offset - budget
                if 0 <= position < len(closing):
                    unfinished = ~(input_ids[:, offset:offset + budget] == end).any(dim=1)
                    scores[unfinished] = -torch.inf
                    scores[unfinished, closing[position]] = 0
                return scores

            output = generate(*args, logits_processor=[close_thinking], **kwargs)
            # TRL cuts at the first EOS. Enforce the answer allowance even on early closes.
            ids = output[:, offset:]
            ends = ids[:, :budget] == end
            cutoff = ends.int().argmax(dim=1) + 1 + cfg.max_completion_length
            early = ends.any(dim=1) & (cutoff < ids.shape[1])
            ids[early, cutoff[early]] = tokenizer.eos_token_id
            return output

        with patch.object(trainer.model, "generate", generate_with_budget):
            result = trainer.train()
    else:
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
    splits = make_splits(cfg.seed, cfg.train_per_size, cfg.eval_per_size, cfg.get("train_max_numbers", (20, 20)))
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
