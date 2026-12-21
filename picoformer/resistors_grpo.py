"""Benchmark Qwen3.5 on resistor network synthesis and optionally train with GRPO."""

import argparse
import json
from fractions import Fraction
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from omegaconf import OmegaConf

from picoformer.countdown_evaluate import thinking_examples
from picoformer.countdown_grpo import load_model, train_policy, training_options, write_json
from picoformer.resistors import (
    curriculum_reward, curriculum_rows, evaluation_rows, needs_mixed_connections, prediction, prompt,
    resistor_reward, training_rows,
)


def summarize(rows):
    def metrics(subset):
        errors = [r["relative_error"] for r in subset if r["valid"]]
        within = sum(100 * abs(Fraction(r["resistance"]) - Fraction(r["target"])) <= Fraction(r["target"])
                     for r in subset if r["valid"])
        return dict(n=len(subset), valid=len(errors), within_1pct=within,
                    exact=sum(r["exact"] for r in subset), optimal=sum(r["optimal"] for r in subset),
                    forced_close=sum(r["forced_close"] for r in subset),
                    median_valid_error=median(errors) if errors else None)

    mixed, simple = [], []
    for row in rows:
        (mixed if needs_mixed_connections(row) else simple).append(row)
    lengths = [row.get("trace_tokens") for row in rows]
    return {
        "all": metrics(rows),
        "mean_thinking_tokens": mean(lengths) if lengths and None not in lengths else None,
        "by_minimum": {str(n): metrics([r for r in rows if r["minimum"] == n]) for n in range(2, 6)},
        "by_size_and_connection": {
            str(n): {key: metrics([r for r in subset if r["minimum"] == n])
                     for key, subset in (("mixed", mixed), ("unmixed", simple))}
            for n in range(2, 6)
        },
        "integer": metrics([r for r in rows if "/" not in r["target"]]),
        "fractional": metrics([r for r in rows if "/" in r["target"]]),
        "mixed_required_at_minimum": metrics(mixed),
        "single_operation_possible_at_minimum": metrics(simple),
    }


def evaluate(model, tokenizer, rows, cfg, destination):
    model.eval()
    results = []
    with destination.open("w") as stream:
        for i in range(0, len(rows), cfg.eval_batch_size):
            replies = thinking_examples(
                model, tokenizer, rows[i:i + cfg.eval_batch_size], budget=cfg.thinking_budget,
                answer_tokens=cfg.max_completion_length, greedy=True,
                prompt_fn=partial(prompt, max_resistors=cfg.max_resistors),
                prediction_fn=partial(prediction, max_resistors=cfg.max_resistors),
            )
            for reply in replies:
                del reply["trace"], reply["raw"]
                print(json.dumps(reply), file=stream)
            stream.flush()
            results.extend(replies)
            print(destination.stem, summarize(results)["all"], flush=True)
    return summarize(results)


def rescore(path):
    """Recreate the problems and recheck saved answers without loading model weights."""
    cfg = OmegaConf.load(path.parent / "config.yaml")
    rows = evaluation_rows(cfg.seed, cfg.eval_per_size)
    results = []
    with path.open() as stream:
        for row, line in zip(rows, stream, strict=True):
            saved = json.loads(line)
            if any(saved[key] != value for key, value in row.items()):
                raise ValueError("Saved problems differ from the seeded benchmark")
            length = saved.get("trace_tokens")
            if length is not None and not 0 <= length <= cfg.thinking_budget:
                raise ValueError("Saved thinking length exceeds the configured budget")
            result = prediction(row, saved["answer"], cfg.max_resistors)
            results.append(dict(result, forced_close=saved["forced_close"], trace_tokens=length))
    return summarize(results)


def training_reward(cfg, tokenizer, out):
    """Keep all curriculum metadata on the reward side of the prompt boundary."""
    end = tokenizer.convert_tokens_to_ids("</think>")
    group = cfg.training.num_generations
    budget = cfg.train_thinking_budget
    bonus = cfg.get("efficiency_bonus", 0)
    if not 0 <= bonus < 0.5:
        raise ValueError("Efficiency bonus must be in [0,0.5)")

    def reward(completions, available, target, **kwargs):
        if cfg.get("part_weight") is not None:
            scores = curriculum_reward(
                completions, available, target, part_weight=cfg.part_weight,
                size_weight=cfg.get("size_weight", 0), partial_scale=cfg.get("partial_scale", 1),
                max_resistors=cfg.max_resistors, **kwargs,
            )
        else:
            scores = resistor_reward(completions, available, target, max_resistors=cfg.max_resistors, **kwargs)
        if not (cfg.get("record_rollouts", False) or bonus):
            return scores
        lengths = [ids.index(end) if end in ids[:budget] else budget for ids in kwargs["completion_ids"]]
        for i in range(0, len(completions), group):
            row = dict(available=available[i], target=target[i], minimum=kwargs["minimum"][i])
            results = [prediction(row, text.partition("</think>")[2], cfg.max_resistors)
                       for text in completions[i:i + group]]
            for j, r in enumerate(results, start=i):
                if r["optimal"]:
                    scores[j] += bonus * min(1.0, (budget - lengths[j]) / (0.75 * budget))
            if cfg.get("record_rollouts", False):
                stats = {k: sum(r[k] for r in results) for k in ("valid", "exact", "optimal")}
                tokens = lengths[i:i + group]
                with (out / "rollouts.jsonl").open("a") as stream:
                    print(json.dumps(dict(row, **stats, mixed=needs_mixed_connections(row),
                                          attempts=group, tokens=sum(tokens), forced=tokens.count(budget))), file=stream)
        return scores

    return reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/resistors.yaml"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--rescore", type=Path, metavar="ANSWERS.jsonl")
    parser.add_argument("--thinking-budget", type=int, help="Override evaluation thinking tokens")
    parser.add_argument("--eval-per-size", type=int)
    parser.add_argument("--train", action="store_true", help="Train a new or continued LoRA adapter")
    parser.add_argument("--training-rows", type=Path, help="Precomputed curriculum inputs")
    parser.add_argument("--adapter", help="Start training from or evaluate a saved adapter")
    parser.add_argument("--skip-baseline", action="store_true", help="Reuse a previously measured base model")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    if args.rescore:
        print(json.dumps(rescore(args.rescore), indent=2))
        return
    cfg = OmegaConf.load(args.config)
    cfg.train = args.train
    if args.adapter:
        cfg.initial_adapter = args.adapter
    if args.skip_baseline and not args.train:
        parser.error("--skip-baseline requires --train")
    if args.eval_per_size is not None:
        cfg.eval_per_size = args.eval_per_size
    if args.thinking_budget is not None:
        cfg.thinking_budget = args.thinking_budget
    if args.max_steps is not None:
        if not args.train:
            parser.error("--max-steps requires --train")
        cfg.training.max_steps = args.max_steps
        cfg.training.warmup_steps = min(cfg.training.warmup_steps, args.max_steps // 10)
    if min(cfg.eval_batch_size, cfg.eval_per_size, cfg.thinking_budget, cfg.max_completion_length) < 1:
        parser.error("Batch size, problem count and token budgets must be positive")
    if not 5 <= cfg.max_resistors <= 128:
        parser.error("Choose a resistor limit from 5 to 128")
    if args.train:
        if min(cfg.train_thinking_budget, cfg.training.max_steps, cfg.train_size) < 1:
            parser.error("Training count, steps and thinking budget must be positive")
        needs_minimum = cfg.get("part_weight") is not None or cfg.get("record_rollouts") or cfg.get("efficiency_bonus")
        if needs_minimum and not cfg.get("curriculum"):
            parser.error("Component rewards, efficiency bonuses and rollout logs require curriculum sampling")
        options = training_options(cfg.training, 1)
    from transformers import set_seed

    set_seed(cfg.seed)
    rows = evaluation_rows(cfg.seed, cfg.eval_per_size)
    if args.train:
        seed = cfg.get("train_seed", cfg.seed)
        if args.training_rows:
            training = json.loads(args.training_rows.read_text())
            keys = {(tuple(row["available"]), row["target"]) for row in training}
            reserved = {tuple(row["available"]) for row in rows}
            if len(training) != cfg.train_size or len(keys) != cfg.train_size or any(a in reserved for a, _ in keys):
                raise ValueError("Wrong number of unique prompts or overlap with held-out resistor sets")
            if any(len(row["components"]) != row["minimum"] for row in training):
                raise ValueError("Training components must witness the minimum")
        elif cfg.get("curriculum"):
            training = curriculum_rows(seed, cfg.train_size, rows, **cfg.curriculum)
        else:
            training = training_rows(seed, cfg.train_size, rows)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, out / "config.yaml")
    model, tokenizer = load_model(cfg, 0)
    if not args.train and cfg.get("initial_adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, cfg.initial_adapter)
        stage = "after"
    else:
        stage = "before"
    if not args.skip_baseline:
        report = evaluate(model, tokenizer, rows, cfg, out / f"{stage}.jsonl")
        write_json(out / f"{stage}.json", report)
        print(json.dumps(report, indent=2))
    if args.train:
        write_json(out / "training_rows.json", training)

        import torch

        model, result = train_policy(
            model, tokenizer, training, cfg, out, options, thinking=True, budget=cfg.train_thinking_budget,
            prompt_fn=partial(prompt, max_resistors=cfg.max_resistors), reward=training_reward(cfg, tokenizer, out),
        )
        model.gradient_checkpointing_disable()
        start = perf_counter()
        after = evaluate(model, tokenizer, rows, cfg, out / "after.jsonl")
        write_json(out / "after.json", after)
        write_json(out / "runtime.json", dict(
            training_seconds=result.metrics["train_runtime"], evaluation_seconds=perf_counter() - start,
            steps=result.global_step, gpu=torch.cuda.get_device_name(),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            versions={k: version(k) for k in ("torch", "trl", "transformers", "peft", "datasets", "accelerate")},
        ))
        print(json.dumps(after, indent=2))


if __name__ == "__main__":
    main()
