"""Export a portable validation set of answers and plot a completed curriculum on CPU."""

import argparse
import csv
import json
from itertools import batched
from pathlib import Path
from statistics import mean

from omegaconf import OmegaConf

from picoformer.resistors_grpo import rescore
from picoformer.resistors_replay import stages

METRICS = ("reward", "optimal_rate", "solve_rate", "valid_rate", "frac_reward_zero_std",
           "entropy", "kl", "grad_norm", "learning_rate", "step_time")
LABELS = {
    "reward": "Reward",
    "optimal_rate": "Exact and minimum (%)",
    "valid_rate": "Valid expressions (%)",
    "frac_reward_zero_std": "Groups with equal rewards (%)",
    "entropy": "Token entropy (nats)",
    "kl": "KL estimate (nats)",
    "grad_norm": "Gradient norm",
    "thinking": "Thinking tokens",
    "forced": "Forced closure (%)",
}
COLORS = ("#00796B", "#3656A4", "#A74C16")


def learning_curve(folder, cfg, start, block_size=25):
    """Align the per-prompt rollout counts with the optimizer's step log."""
    history = json.loads((folder / "training.json").read_text())
    steps = [r for r in history if "reward" in r]
    groups = list(map(json.loads, (folder / "rollouts.jsonl").read_text().splitlines()))
    if len(steps) != cfg.training.max_steps or len(groups) != cfg.train_size:
        raise ValueError(f"Incomplete training logs for {folder}")
    inputs = json.loads((folder / "training_rows.json").read_text())
    expected = {(tuple(row["available"]), row["target"]) for row in inputs}
    actual = {(tuple(row["available"]), row["target"]) for row in groups}
    if expected != actual or len(actual) != len(groups):
        raise ValueError(f"Rollout prompts differ from training inputs at {folder}")
    for row, batch in zip(steps, batched(groups, len(groups) // len(steps)), strict=True):
        n = sum(r["attempts"] for r in batch)
        row["thinking"] = sum(r["tokens"] for r in batch) / n
        row["forced"] = sum(r["forced"] for r in batch) / n
        if abs(row["optimal_rate"] - sum(r["optimal"] for r in batch) / n) > 1e-6:
            raise ValueError(f"Rollouts disagree with logged accuracy at step {row['step']}")
    for block in batched(steps, block_size):
        yield dict(stage=folder.name, step=start + block[-1]["step"],
                   **{k: mean(r[k] for r in block) for k in (*METRICS, "thinking", "forced")})


def export_answers(inputs, destination):
    """Keep only answer text, problem identity and decoding metadata for CPU verification."""
    destination.mkdir(parents=True, exist_ok=True)
    fields = ("seed", "eval_per_size", "model", "revision", "thinking_budget", "max_completion_length",
              "eval_batch_size", "max_resistors")
    first = next(iter(inputs.values()))
    common = OmegaConf.masked_copy(OmegaConf.load(first.parent / "config.yaml"), fields)
    OmegaConf.save(common, destination / "config.yaml")
    for name, path in inputs.items():
        if OmegaConf.masked_copy(OmegaConf.load(path.parent / "config.yaml"), fields) != common:
            raise ValueError(f"Evaluation settings differ at {path}")
        keys = ("available", "target", "minimum", "answer", "trace_tokens", "forced_close", "finished")
        compact = destination / f"{name}.jsonl"
        with compact.open("w") as stream:
            for row in map(json.loads, path.read_text().splitlines()):
                print(json.dumps({key: row[key] for key in keys}, separators=(",", ":")), file=stream)
        scores = rescore(compact)
        recorded = json.loads(path.with_suffix(".json").read_text())
        if any(scores[k] != value for k, value in recorded.items()):
            raise ValueError(f"CPU rescore disagrees at {path}")


def export(run, destination, base, previous, long_baseline=None, previous_horizons=None):
    inputs = {"zero-shot": base / "before.jsonl", "nine-stage": previous / "after.jsonl"}
    offset = 0
    curve = []
    for folder, cfg in stages(run):
        inputs[folder.name] = folder / "after.jsonl"
        curve.extend(learning_curve(folder, cfg, offset))
        offset += cfg.training.max_steps
    export_answers(inputs, destination)
    if long_baseline:
        budget = OmegaConf.load(long_baseline / "config.yaml").thinking_budget
    for folder in run.glob("horizon-*"):
        if folder.is_dir():
            answers = {"final": folder / "after.jsonl"}
            if previous_horizons:
                answers["nine-stage"] = previous_horizons / folder.name / "after.jsonl"
            if long_baseline and folder.name == f"horizon-{budget}":
                answers["zero-shot"] = long_baseline / "before.jsonl"
            export_answers(answers, destination / folder.name)
    with (destination / "training.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=curve[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(curve)


def plot(directory):
    import matplotlib.pyplot as plt
    import numpy as np

    with (directory / "training.csv").open() as stream:
        data = list(csv.DictReader(stream))
    names = list(dict.fromkeys(r["stage"] for r in data))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#CBD5E1", "text.color": "#152C42", "font.size": 10})
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, layout="constrained")
    for ax, (key, label) in zip(axes.flat, LABELS.items(), strict=True):
        for name, color in zip(names, COLORS, strict=True):
            rows = [r for r in data if r["stage"] == name]
            scale = 100 if "%" in label else 1
            ax.plot([int(r["step"]) for r in rows], [scale * float(r[key]) for r in rows],
                    color=color, lw=1.8, label=name.capitalize())
        ax.set_title(label, loc="left", fontsize=11, weight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.set_ylim(bottom=0)
        if "%" in label:
            ax.set_ylim(0, 103)
    for ax in axes[-1]:
        ax.set_xlabel("Optimizer step")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(directory / "learning.png", dpi=170)
    plt.close(fig)

    models = ["zero-shot", "nine-stage", *names]
    reports = [rescore(directory / f"{name}.jsonl") for name in models]
    slices = {
        "Overall": lambda r: r["all"],
        "Five resistors": lambda r: r["by_minimum"]["5"],
        "Mixed": lambda r: r["mixed_required_at_minimum"],
        "Five and mixed": lambda r: r["by_size_and_connection"]["5"]["mixed"],
    }
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1), sharey=True, layout="constrained")
    for ax, (name, subset) in zip(axes, slices.items(), strict=True):
        scores = [subset(r) for r in reports]
        x = np.arange(len(scores))
        bars = ax.bar(x, [100 * s["optimal"] / s["n"] for s in scores], color=["#8798A8", "#334155", *COLORS])
        ax.bar_label(bars, labels=[str(s["optimal"]) for s in scores], padding=3)
        ax.set_xticks(x, ["Base", "Prior", "S1", "S2", "S3"], fontsize=9)
        ax.set_title(f"{name}  (n={scores[0]['n']})", fontsize=11, weight="bold")
        ax.set_ylim(0, 100)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Exact and minimum (%)")
    fig.savefig(directory / "validation.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Export from local training artifacts before plotting")
    parser.add_argument("--base", type=Path, default=Path("outputs/resistors/base512"))
    parser.add_argument("--previous", type=Path, default=Path("outputs/resistors/precision512"))
    parser.add_argument("--long-baseline", type=Path, help="Optional baseline for a longer thinking budget")
    parser.add_argument("--previous-horizons", type=Path, help="Matching horizon-* evaluations of the previous adapter")
    parser.add_argument("--directory", type=Path, default=Path("docs/resistors-results"))
    args = parser.parse_args()
    if args.run:
        export(args.run, args.directory, args.base, args.previous, args.long_baseline, args.previous_horizons)
    plot(args.directory)


if __name__ == "__main__":
    main()
