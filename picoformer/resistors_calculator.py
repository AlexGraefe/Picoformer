"""Zero-shot resistor synthesis with interleaved or upfront calculator calls."""
import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from picoformer.countdown_evaluate import thinking_examples
from picoformer.countdown_grpo import load_model, write_json
from picoformer.resistors import evaluate_expression, evaluation_rows, prediction, prompt
from picoformer.resistors_grpo import summarize


QUERY_TOKENS = 64
QUERIES = 3


def query_batch(model, tokenizer, rows, histories):
    requests = []
    for row, history in zip(rows, histories, strict=True):
        content = (prompt(row) + "\nYou can test candidate circuits with an exact resistance calculator. "
                   "The following are your calculator queries and their results so far.\n" + history +
                   "\nChoose a circuit to test next. Output only its network expression as the calculator argument.")
        requests.append(tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False))
    inputs = tokenizer(requests, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=QUERY_TOKENS,
                                disable_compile=True, use_cache=True)
    return tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def evaluate_batch(model, tokenizer, rows, cfg):
    histories = ["" for _ in rows]
    logs = [[] for _ in rows]
    for _ in range(QUERIES):
        queries = query_batch(model, tokenizer, rows, histories)
        for i, query in enumerate(queries):
            expression = query.strip()
            try:
                value, _ = evaluate_expression(expression, rows[i]["available"], cfg.max_resistors)
                result = str(value) + " Ohm"
            except ValueError as exc:
                result = "Error: " + str(exc)
            logs[i].append(dict(expression=expression, result=result))
            histories[i] += f"Query: {expression}\nCalculator: {result}\n"
    augmented = [dict(row, calculator=log, history=history)
                 for row, log, history in zip(rows, logs, histories, strict=True)]
    replies = thinking_examples(
        model, tokenizer, augmented, budget=cfg.thinking_budget - QUERIES * QUERY_TOKENS,
        answer_tokens=cfg.max_completion_length, greedy=True,
        prompt_fn=lambda row: prompt(row) + "\nYour exact network calculator returned:\n" +
        row["history"] + "\nUse these results to choose your final expression.",
        prediction_fn=prediction)
    for reply in replies:
        for key in ("trace", "raw", "history"):
            del reply[key]
    return replies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interleaved", action="store_true", help="Allow optional calls inside thinking")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    run_batch = evaluate_batch
    if args.interleaved:
        from picoformer.resistors_interleaved import evaluate_batch as run_batch
    minimum_budget = 1 if args.interleaved else QUERIES * QUERY_TOKENS + 1
    if cfg.thinking_budget < minimum_budget or cfg.max_resistors != 16:
        parser.error(f"Use a thinking budget of at least {minimum_budget} and the benchmark limit of 16 resistors")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, out / "config.yaml")
    rows = evaluation_rows(cfg.seed, cfg.eval_per_size)
    model, tokenizer = load_model(cfg, 0)
    model.eval()
    results = []
    with (out / "before.jsonl").open("w") as stream:
        for start in range(0, len(rows), cfg.eval_batch_size):
            replies = run_batch(model, tokenizer, rows[start:start + cfg.eval_batch_size], cfg)
            for reply in replies:
                print(json.dumps(reply), file=stream)
            stream.flush()
            results.extend(replies)
            print(summarize(results)["all"], flush=True)
    write_json(out / "before.json", summarize(results))


if __name__ == "__main__":
    main()
