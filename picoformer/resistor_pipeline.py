"""No-tool Qwen3.5 resistor selection. See docs/resistors.md for the recipe."""
import argparse
import json
import random
import time
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from pathlib import Path

from picoformer.resistors import (
    VALUES, evaluation_rows, minimum_size, parallel, prediction, sample_target,
)

OUT = Path("outputs/resistors/no-tools-4b")
SEED = 2026
BUDGET = 512
ANSWER = 64
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def kind(values, target, n):
    for parts in combinations_with_replacement(values, n):
        if sum(parts) == target:
            return "series"
    for parts in combinations_with_replacement(values, n):
        if sum(Fraction(1, r) for r in parts) == 1 / target:
            return "parallel"
    return "mixed"


def validation(max_size=4):
    """Extend the existing benchmark to fixed topology quotas."""
    original = evaluation_rows(SEED, 32)
    reserved = {tuple(r["available"]) for r in original}
    pool = sorted(set(combinations(VALUES, 3)) - reserved)
    rng = random.Random(SEED + 1)
    rows = []
    for n in range(2, max_size + 1):
        for topology in ("series", "parallel", "mixed"):
            if n == 2 and topology == "mixed":
                continue
            group = [dict(r, topology=topology) for r in original if r["minimum"] == n
                     and kind(r["available"], Fraction(r["target"]), n) == topology]
            while len(group) < (64 if topology == "mixed" else 32):
                values = rng.choice(pool)
                target = sample_target(rng, values, n)
                if minimum_size(values, target, n) == n and kind(values, target, n) == topology:
                    group.append(dict(available=list(values), target=str(target), minimum=n, topology=topology))
                    pool.remove(values)
            rows.extend(group)
    rng.shuffle(rows)
    return rows, pool


def question(row):
    values = ", ".join(map(str, row["available"]))
    target = row["target"]
    approx = f" (~{float(Fraction(target)):.9g})" if "/" in target else ""
    return (f"Resistors (ohms, reusable): {values}\nTarget: {target}{approx}\n"
            "Return only the shortest exact network using series(...) and parallel(...).")


def load(adapter=None, train=False):
    from omegaconf import OmegaConf
    from picoformer.countdown_grpo import load_model
    from transformers import set_seed
    set_seed(SEED)
    cfg = OmegaConf.create(dict(model="Qwen/Qwen3.5-4B", revision=REVISION, cache_dir="/data/models"))
    model, tok = load_model(cfg, 0)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, OUT / adapter, is_trainable=train)
    return model, tok


def evaluate(model, tok, rows, name, batch, thinking=True):
    import torch
    from picoformer.countdown_evaluate import thinking_examples
    from picoformer.countdown_grpo import render
    model.eval()
    total = mixed = nm = 0
    start = time.monotonic()
    with (OUT / f"{name}.jsonl").open("w") as stream, torch.inference_mode():
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            if thinking:
                results = thinking_examples(model, tok, part, budget=BUDGET, answer_tokens=ANSWER,
                                            greedy=True, prompt_fn=question, prediction_fn=prediction)
            else:
                texts = [render(tok, r, prompt_fn=question) for r in part]
                inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
                out = model.generate(**inputs, do_sample=False, max_new_tokens=ANSWER, use_cache=True,
                                     disable_compile=True)
                answers = tok.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                results = [dict(prediction(r, a), trace_tokens=0, forced_close=False)
                           for r, a in zip(part, answers, strict=True)]
            for r in results:
                r.pop("raw", None)
                r.pop("trace", None)
                print(json.dumps(r), file=stream)
                total += r["optimal"]
                if r["topology"] == "mixed":
                    mixed += r["optimal"]
                    nm += 1
            stream.flush()
            print(name, f"{total}/{i + len(part)} mixed {mixed}/{nm}", round(time.monotonic()-start), "s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["zero", "direct", "thinking", "sft", "rl", "prepare"])
    parser.add_argument("--adapter")
    parser.add_argument("--name")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--thinking-weight", type=float, default=1.0)
    parser.add_argument("--extend", action="store_true", help="Study the remaining 4-part cases with replay")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    rows, pool = validation()
    if args.stage == "prepare":
        (OUT / "validation.json").write_text(json.dumps(rows, indent=2))
        prepare(pool)
    elif args.stage == "sft":
        sft(args)
    elif args.stage == "rl":
        rl(args)
    else:
        model, tok = load(args.adapter)
        evaluate(model, tok, rows, args.name or args.stage, args.batch, args.stage != "direct")


def networks(values, max_size=4):
    """Dynamic programming over exact resistances, retaining shortest witnesses."""
    levels = [{}, {Fraction(v): ("", (str(v),)) for v in values}]
    seen = set(levels[1])
    for n in range(2, max_size + 1):
        level = {}
        for left in range(1, n // 2 + 1):
            for a, ta in levels[left].items():
                for b, tb in levels[n - left].items():
                    for op, value in (("series", a + b), ("parallel", parallel(a, b))):
                        if value in seen:
                            continue
                        parts = []
                        for root, children in (ta, tb):
                            if not root or root == op:
                                parts.extend(children)
                            else:
                                parts.append(f"{root}({','.join(children)})")
                        parts.sort(key=lambda s: (not s.isdigit(), len(s), s))
                        candidate = (op, tuple(parts))
                        if value not in level or len(parts) > len(level[value][1]):
                            level[value] = candidate
        seen.update(level)
        levels.append(level)
        for value, (op, parts) in level.items():
            yield dict(available=list(values), target=str(value), minimum=n,
                       topology=op if len(parts) == n else "mixed",
                       solution=f"{op}({','.join(parts)})")


def prepare(pool):
    rng = random.Random(SEED)
    groups = {2: [], 3: [], 4: []}
    for values in pool:
        for row in networks(values):
            groups[row["minimum"]].append(row)
    for group in groups.values():
        rng.shuffle(group)
    print("available", {n: len(g) for n, g in groups.items()})
    rl_rows = groups[2][:256] + groups[3][:1536] + groups[4][:2304]
    rng.shuffle(rl_rows)
    train = groups[2][256:] + groups[3][1536:] + groups[4][2304:50000]
    rng.shuffle(train)
    extra = groups[4][50000:]
    for name, data in [("train", train), ("reinforce", rl_rows), ("extra", extra)]:
        print(name, len(data))
        with (OUT / f"{name}.jsonl").open("w") as stream:
            for row in data:
                print(json.dumps(row), file=stream)


def records(name):
    with (OUT / f"{name}.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def sft(args):
    import math
    import torch
    from peft import get_peft_model, LoraConfig
    from picoformer.countdown_grpo import render
    model, tok = load(args.adapter, train=True)
    if not args.adapter:
        model = get_peft_model(model, LoraConfig(
            r=32, lora_alpha=64, target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                  "in_proj_qkv", "out_proj"],
            task_type="CAUSAL_LM",
        ))
    model.print_trainable_parameters()
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    rows = records("train")
    rng = random.Random(SEED)
    if args.extend:
        rows = records("extra") + rng.sample([r for r in rows if r["minimum"] <= 3], 24000)
        rng.shuffle(rows)
    def batches():
        while True:
            for i in range(0, len(rows) - args.batch + 1, args.batch):
                batch = rows[i:i + args.batch]
                texts = [render(tok, r, prompt_fn=question) for r in batch]
                prompts = tok(texts, add_special_tokens=False).input_ids
                solutions = tok([r["solution"] for r in batch], add_special_tokens=False).input_ids
                length = max(len(p) + len(s) for p, s in zip(prompts, solutions))
                x = torch.full((len(batch), length), tok.pad_token_id)
                labels = torch.full_like(x, -100)
                for j, (p, s) in enumerate(zip(prompts, solutions)):
                    x[j, :len(p)+len(s)] = torch.tensor(p+s)
                    labels[j, len(p)-1:len(p)+len(s)] = torch.tensor(s+[tok.eos_token_id])
                yield x.cuda(), labels.cuda()
            rng.shuffle(rows)
    iterator = batches()
    start = time.monotonic()
    accum = max(1, 32 // args.batch)
    metrics = []
    for step in range(1, args.steps+1):
        lr = (args.lr or 0.0002) * min(step/60, 0.6 + 0.4*math.cos(math.pi*step/args.steps))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, labels = next(iterator)
            with torch.autocast("cuda", torch.bfloat16):
                hidden = model.base_model.model.model(x, use_cache=False).last_hidden_state
                active = labels != -100
                logits = model.get_output_embeddings()(hidden[active])
                loss = torch.nn.functional.cross_entropy(logits, labels[active])
            metrics.append(loss.detach())
            (loss / accum).backward()
            del hidden, logits, loss
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step <= 3 or step % 10 == 0:
            print("step", step, "loss", round(torch.stack(metrics).mean().item(), 5),
                  "norm", round(norm.item(), 3), "lr", round(lr, 7),
                  "sec", round(time.monotonic()-start, 1),
                  "MB", torch.cuda.max_memory_allocated()//2**20)
            metrics.clear()
        if step == 100 or step % 250 == 0 or step == args.steps:
            model.save_pretrained(OUT / f"{args.name or 'sft'}-{step}")


def rl(args):
    """Continue the SFT adapter with on-policy, group-relative rewards."""
    import re
    from omegaconf import OmegaConf
    from picoformer.countdown_grpo import train_policy
    from picoformer.resistors import curriculum_reward

    if not args.adapter or args.batch % 4:
        raise ValueError("RL needs an SFT adapter and a rollout batch divisible by four")
    out = OUT / (args.name or "rl")
    out.mkdir(exist_ok=False)
    data = records("reinforce")
    for row in data:
        row["components"] = list(map(int, re.findall(r"\d+", row.pop("solution"))))
    model, tok = load()
    cfg = OmegaConf.create(dict(seed=SEED, initial_adapter=str(OUT / args.adapter),
                                mask_forced_close=True, max_completion_length=ANSWER,
                                train_thinking_budget=BUDGET, thinking_weight=args.thinking_weight))
    options = dict(max_steps=args.steps, per_device_train_batch_size=1,
                   gradient_accumulation_steps=args.batch, num_generations=4,
                   temperature=0.95, scale_rewards="group", beta=0.0,
                   learning_rate=args.lr or 0.000008, warmup_steps=min(8, args.steps // 10),
                   lr_scheduler_type="cosine", logging_steps=1, save_steps=25,
                   save_only_model=True, save_total_limit=4)
    OmegaConf.save(OmegaConf.merge(cfg, {"training": options}), out / "config.yaml")
    end = tok.convert_tokens_to_ids("</think>")

    def reward(completions, available, target, components, completion_ids, **kwargs):
        rewards = curriculum_reward(completions, available, target, components,
                                    part_weight=0.35, size_weight=0.1, **kwargs)
        with (out / "rewards.jsonl").open("a") as stream:
            for ids, score, values, goal in zip(completion_ids, rewards, available, target, strict=True):
                length = ids.index(end) if end in ids[:BUDGET] else BUDGET
                print(json.dumps(dict(available=values, target=goal, reward=score,
                                      trace_tokens=length, optimal=score == 2)), file=stream)
        return rewards

    train_policy(model, tok, data, cfg, out, options, prompt_fn=question, reward=reward,
                 thinking=True, budget=BUDGET)


if __name__ == "__main__":
    main()
