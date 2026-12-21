"""Inject exact circuit resistances into an ongoing Qwen reasoning trace."""
from collections import deque
from dataclasses import dataclass, field

import re

import torch

from picoformer.resistors import evaluate_expression, prediction, prompt


@dataclass
class Session:
    row: dict
    pending: deque = field(default_factory=deque)
    calls: list = field(default_factory=list)
    query: list | None = None
    thinking: bool = True
    forced_close: bool = False
    inserted: bool = False
    spent: int = 0
    turn_spent: int = 0
    answer_start: int | None = None


def render_prompts(tokenizer, rows, cfg):
    tool = {"type": "function", "function": {
        "name": "resistance", "description": "Evaluate one resistor circuit and return its exact resistance in ohms.",
        "parameters": {"type": "object", "properties": {"network": {
            "type": "string", "description": "A circuit built with available integer values, series and parallel."
        }}, "required": ["network"]}}}
    instructions = ("\nYou may use the resistance tool while solving this problem. "
                    "Read the returned resistance and continue reasoning or call again as needed. "
                    "Submit just one final circuit when finished.")
    return [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt(row, cfg.max_resistors) + instructions}],
        tools=[tool], tokenize=False, add_generation_prompt=True, enable_thinking=True) for row in rows]


def evaluate_batch(model, tokenizer, rows, cfg, *, sample=False):
    prompts = render_prompts(tokenizer, rows, cfg)
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    offset = inputs.input_ids.shape[1]
    sessions = [Session(row) for row in rows]
    start, stop, end = tokenizer.convert_tokens_to_ids(["<tool_call>", "</tool_call>", "</think>"])
    closing = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
    eos = tokenizer.eos_token_id
    terminal = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    assert terminal != eos

    environment_positions = [set() for _ in rows]

    def step(ids, scores):
        position = ids.shape[1] - offset
        previous = ids[:, -1].tolist()
        indices, forced = [], []
        for i, (s, token) in enumerate(zip(sessions, previous, strict=True)):
            if position and not s.inserted and token == eos:
                indices.append(i)
                forced.append(terminal)
                continue
            if position and not s.inserted:
                if token == end and s.thinking:
                    s.thinking = False
                    s.answer_start = position
                elif token == start and s.query is None:
                    s.query = []
                elif token == stop and s.query is not None:
                    expression = tokenizer.decode(s.query).strip()
                    arguments = re.fullmatch(
                        r"<function=resistance>\s*<parameter=network>\s*(.*?)\s*</parameter>"
                        r"\s*</function>", expression, re.DOTALL)
                    if arguments:
                        expression = arguments.group(1).strip()
                    try:
                        value, _ = evaluate_expression(expression, s.row["available"], cfg.max_resistors)
                        result = f"{value} Ohm"
                    except ValueError as exc:
                        result = f"Error: {exc}"
                    s.calls.append(dict(expression=expression, result=result, at_token=s.spent))
                    feedback = f"\n<tool_response>{result}</tool_response>\n"
                    if not s.thinking:
                        feedback = ("<|im_end|>\n<|im_start|>user\n" + feedback.strip() +
                                    "<|im_end|>\n<|im_start|>assistant\n<think>\n")
                    s.pending.extend(tokenizer.encode(feedback, add_special_tokens=False))
                    s.thinking = True
                    s.turn_spent = 0
                    s.answer_start = None
                    s.query = None
                elif s.query is not None:
                    s.query.append(token)
                elif s.thinking:
                    s.spent += 1
                    s.turn_spent += 1
            if position and s.inserted and token == end:
                s.thinking = False
                s.answer_start = position
            if s.query is not None and len(s.query) >= 128:
                s.pending.append(stop)
                # Process the forced call delimiter like a sampled delimiter on the next step.
                s.query = s.query[:128]
            if s.thinking and s.query is None and not s.pending and (
                s.spent >= cfg.thinking_budget or s.turn_spent >= 512
            ):
                s.pending.extend(closing)
                s.forced_close = True
            if s.query is not None or len(s.calls) >= 8 or (s.spent >= cfg.thinking_budget and s.calls and
                                      s.calls[-1]["at_token"] == s.spent):
                scores[i, start] = -torch.inf
            s.inserted = bool(s.pending)
            if s.pending:
                indices.append(i)
                next_token = s.pending.popleft()
                forced.append(next_token)
                if next_token == stop and s.query is not None:
                    s.inserted = False
            elif s.query is None and s.answer_start is not None and position - s.answer_start >= cfg.max_completion_length:
                indices.append(i)
                forced.append(terminal)
        if indices:
            if sample:
                for i in indices:
                    environment_positions[i].add(position)
            scores[indices] = -torch.inf
            scores[indices, forced] = 0
        return scores

    # Each call can add argument tokens, a tool response and a fresh answer turn.
    limit = min(8192, cfg.thinking_budget + 9 * cfg.max_completion_length + 8 * (128 + 96) + 32)
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=sample, **({"temperature": 1.0, "top_p": 1.0, "top_k": 0} if sample else {}), use_cache=True, disable_compile=True,
                                   max_new_tokens=limit, eos_token_id=terminal, logits_processor=[step])
    replies = []
    for i, (s, tokens) in enumerate(zip(sessions, generated[:, offset:].tolist(), strict=True)):
        policy_tokens = tokens[:tokens.index(terminal)] if terminal in tokens else tokens
        if terminal in tokens:
            tokens = tokens[:tokens.index(terminal)]
            if tokens and tokens[-1] == eos:
                tokens.pop()
        truncated = terminal not in generated[i, offset:].tolist() and len(tokens) == limit
        answer = tokenizer.decode(tokens[len(tokens) - tokens[::-1].index(end):]) if end in tokens and not truncated else ""
        replies.append(dict(prediction(s.row, answer, cfg.max_resistors), calculator=s.calls,
                            forced_close=s.forced_close, truncated=truncated))
        if sample:
            replies[-1].update(prompt_ids=inputs.input_ids[i][inputs.attention_mask[i].bool()].tolist(),
                               completion_ids=policy_tokens,
                               env_mask=[int(j not in environment_positions[i]) for j in range(len(policy_tokens))])
    return replies
