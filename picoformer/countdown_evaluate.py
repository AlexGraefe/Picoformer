"""Measure retained Countdown checkpoints and collect separate thinking-mode replies."""

import argparse
import json
import random
from pathlib import Path

from omegaconf import OmegaConf

from picoformer.countdown import prompt
from picoformer.countdown_grpo import evaluate, load_model, prediction, write_json

THINK_LIMIT = 4096


def example_indices(test):
    rng = random.Random(2026)
    return [i for size in (3, 4) for i in
            sorted(rng.sample([j for j, p in enumerate(test) if len(p["numbers"]) == size], 5))]


def thinking_examples(model, tokenizer, rows, *, budget=None, answer_tokens=128, greedy=False,
                      prompt_fn=prompt, prediction_fn=prediction):
    budget = THINK_LIMIT if budget is None else budget
    sampling = {"do_sample": False} if greedy else dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
    import torch

    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_fn(row)}],
        add_generation_prompt=True, enable_thinking=True, tokenize=False,
    ) for row in rows]
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    offset = inputs.input_ids.shape[1]
    end = tokenizer.convert_tokens_to_ids("</think>")
    closing = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)

    def limit_thinking(input_ids, scores):
        position = input_ids.shape[1] - offset - budget
        if 0 <= position < len(closing):
            unfinished = ~(input_ids[:, offset:offset + budget] == end).any(dim=1)
            scores[unfinished] = -torch.inf
            scores[unfinished, closing[position]] = 0
        return scores

    with torch.inference_mode():
        output = model.generate(
            **inputs, **sampling,
            max_new_tokens=budget + len(closing) + answer_tokens, use_cache=True,
            disable_compile=True, logits_processor=[limit_thinking],
        )
    replies = []
    for row, tokens in zip(rows, output[:, offset:].tolist(), strict=True):
        finished = tokenizer.eos_token_id in tokens
        if finished:
            tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
        cutoff = tokens.index(end) if end in tokens else len(tokens)
        trace = tokenizer.decode(tokens[:cutoff])
        answer = tokenizer.decode(tokens[cutoff + 1:])
        replies.append(dict(prediction_fn(row, answer), trace=trace, trace_tokens=min(cutoff, budget),
                            forced_close=cutoff >= budget, finished=finished,
                            raw=tokenizer.decode(tokens)))
    return replies


def collect(directory, steps, examples):
    import torch
    from accelerate import PartialState
    from peft import PeftModel
    from transformers import set_seed

    cfg = OmegaConf.load(directory / "config.yaml")
    state = PartialState()
    if state.num_processes != 1:
        raise ValueError("Select one GPU per evaluation process")
    set_seed(cfg.seed)
    test = [dict(p, split="test") for p in json.loads((directory / "problems.json").read_text())["test"]]
    model, tokenizer = load_model(cfg, 0)

    def load_adapter(path):
        adapted = PeftModel.from_pretrained(model, path).eval()
        # Match TRL's QLoRA adapter cast during training and final evaluation.
        if cfg.get("nf4", False):
            for name, param in adapted.named_parameters():
                if ".lora_" in name:
                    param.data = param.data.to(torch.bfloat16)
        return adapted

    for step in steps:
        checkpoint = directory / f"checkpoint-{step}"
        adapted = load_adapter(checkpoint)
        evaluate(adapted, tokenizer, test, cfg, directory / f"test-{step}.jsonl", state)
        model = adapted.unload()
    if examples:
        adapted = load_adapter(directory / "adapter")
        selected = [dict(test[i], index=i) for i in example_indices(test)]
        set_seed(cfg.seed)
        replies = thinking_examples(adapted, tokenizer, selected)
        write_json(directory / "thinking-sampled.json", replies)
        print(f"{len(replies)} responses, {sum(r['forced_close'] for r in replies)} at thinking limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, nargs="*", default=[])
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    collect(args.directory, args.steps, args.examples)
