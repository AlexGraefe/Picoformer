"""Paired greedy evaluation with the training run's thinking budget."""

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf
from peft import PeftModel
from transformers import set_seed

from picoformer.countdown_evaluate import thinking_examples
from picoformer.countdown_grpo import compare, evaluation_rows, load_model, write_json


def run(directory):
    cfg = OmegaConf.load(directory / "config.yaml")
    set_seed(cfg.seed)
    rows = evaluation_rows(json.loads((directory / "problems.json").read_text()))
    out = directory / "thinking"
    out.mkdir(exist_ok=True)
    model, tokenizer = load_model(cfg, 0)

    def evaluate(current, name):
        current.eval()
        results = []
        with (out / f"{name}.jsonl").open("w") as stream:
            for start in range(0, len(rows), cfg.eval_batch_size):
                batch = thinking_examples(
                    current, tokenizer, rows[start:start + cfg.eval_batch_size],
                    budget=cfg.thinking_budget, answer_tokens=cfg.max_completion_length, greedy=True,
                )
                for row in batch:
                    results.append(row)
                    print(json.dumps(row), file=stream)
                stream.flush()
                print(name, len(results), sum(r["solved"] for r in results), flush=True)
        return results

    before = evaluate(model, "before")
    after = evaluate(PeftModel.from_pretrained(model, directory / "adapter"), "after")
    report = compare(before, after)
    report.update(thinking_budget=cfg.thinking_budget, answer_tokens=cfg.max_completion_length, greedy=True)
    write_json(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
