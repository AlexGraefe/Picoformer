"""Prepare a disjoint curriculum and train one fresh GRPO optimizer per stage."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from picoformer.countdown_grpo import training_options, write_json
from picoformer.resistors import curriculum_rows, evaluation_rows

DEFAULT_CONFIG = Path("config/resistors_curriculum.yaml")


def stages(root, config=DEFAULT_CONFIG):
    base = OmegaConf.load(config)
    schedule = base.pop("stages")
    parent = None
    for name, changes in schedule.items():
        cfg = OmegaConf.merge(base, changes)
        if cfg.thinking_budget != 512 or cfg.train_thinking_budget != 512:
            raise ValueError(f"{name} must use the 512-token budget")
        if cfg.get("initial_adapter"):
            raise ValueError("Adapters are inherited only from the preceding stage")
        if parent is not None:
            cfg.initial_adapter = str(parent / "adapter")
        options = training_options(cfg.training, 1)
        batch = options["per_device_train_batch_size"] * options["gradient_accumulation_steps"]
        cfg.train_size = options["max_steps"] * (batch // options["num_generations"])
        yield root / name, cfg
        parent = root / name


def prepare(root, config=DEFAULT_CONFIG):
    root.mkdir(parents=True, exist_ok=False)
    previous = []
    validation = None
    for folder, cfg in stages(root, config):
        rows = evaluation_rows(cfg.seed, cfg.eval_per_size)
        if validation is not None and validation != rows:
            raise ValueError("All stages must share a validation split")
        validation = rows
        training = curriculum_rows(cfg.train_seed, cfg.train_size, rows, excluded=previous, **cfg.curriculum)
        previous.extend(training)
        write_json(folder.with_suffix(".json"), training)
        OmegaConf.save(cfg, folder.with_suffix(".yaml"))
        print(f"{folder.name} prepared {len(training)} prompts", flush=True)
    keys = {(tuple(row["available"]), row["target"]) for row in previous}
    held_out = {tuple(row["available"]) for row in validation}
    if len(keys) != len(previous) or any(values in held_out for values, _ in keys):
        raise ValueError("Repeated training prompt or held-out resistor set")
    write_json(root / "validation.json", validation)
    print(f"Verified {len(keys)} unique prompts excluding {len(held_out)} validation sets", flush=True)


def run_stage(folder):
    from picoformer.resistors_grpo import rescore

    command = [
        sys.executable, "-u", "-m", "picoformer.resistors_grpo", "--train", "--skip-baseline",
        "--config", str(folder.with_suffix(".yaml")), "--training-rows", str(folder.with_suffix(".json")),
        "--output-dir", str(folder),
    ]
    print(f"Starting {folder}", flush=True)
    start = time.monotonic()
    with folder.with_suffix(".log").open("x") as log, folder.with_suffix(".csv").open("x") as stats:
        print("elapsed_s,utilization_pct,memory_mib,total_mib", file=stats)
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                gpu = subprocess.run([
                    "nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ], text=True, capture_output=True)
                if gpu.returncode == 0:
                    print(f"{time.monotonic() - start:.2f},{gpu.stdout.strip()}", file=stats, flush=True)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode:
                raise RuntimeError(f"Stage failed with code {process.returncode}, see {log.name}")
    report = rescore(folder / "after.jsonl")
    if report != json.loads((folder / "after.json").read_text()):
        raise ValueError(f"{folder} CPU rescoring mismatch")
    write_json(folder / "rescored.json", report)
    print(folder.name, report["all"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.output_dir, args.config)
    for folder, _ in stages(args.output_dir, args.config):
        run_stage(folder)


if __name__ == "__main__":
    main()
