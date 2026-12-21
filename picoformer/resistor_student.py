"""Distill verified 27B completions into the 4B model and score each epoch."""
import argparse
import fcntl
import json
import math
import os
import random
import shutil
import time

from picoformer.resistor_distill import (
    ANSWER, BUDGET, OUT, ROOT, SEED, extra_problems, key, problems, read, validate, write,
)
from picoformer.resistors import prediction, prompt

EPOCHS = 5
BATCH_SIZE = 8
PEAK_LR = 5e-5
EXPANDED = os.environ.get("PICOFORMER_SFT_EXPANDED") == "1"
RUN = OUT / ("sft-expanded" if EXPANDED else "sft")
BASE = RUN / "qwen3.5-4b-4096"
REFERENCE = RUN / "qwen3.6-27b-4096"


def collect(rows, paths):
    expected = {key(r): r for r in rows}
    answers = {}
    for path in paths:
        for response in read(path):
            k = key(response)
            if k in answers or k not in expected:
                raise ValueError(f"Unexpected or duplicate row in {path}: {k}")
            row = expected[k]
            result = prediction(row, response["answer"])
            if any(response[field] != result[field] for field in ("minimum", "optimal", "valid", "exact")):
                raise ValueError(f"Rescore failed in {path}: {k}")
            if response["trace_tokens"] > BUDGET:
                raise ValueError(f"Over budget in {path}: {k}")
            answers[k] = dict(response, **result)
    if answers.keys() != expected.keys():
        raise ValueError(f"Missing {len(expected.keys() - answers.keys())} predictions from {paths}")
    return [answers[key(row)] for row in rows]


def training_data(expanded):
    train, test = problems()
    teachers = validate(train, OUT / "teacher.jsonl", complete=True)
    if expanded:
        extra = extra_problems(train, test)
        if extra != list(read(OUT / "train-extra.jsonl")):
            raise ValueError("Saved expansion differs from expected training prompts")
        teachers.update(validate(extra, OUT / "teacher-extra.jsonl", complete=True))
        train = train + extra
    rows = train + test[128:]
    if len({key(r) for r in rows}) != len(rows):
        raise ValueError("Duplicate training problem")
    if {tuple(r["available"]) for r in rows} & {tuple(r["available"]) for r in test[:128]}:
        raise ValueError("Held-out resistor set in training")
    teachers.update(validate(test[128:], OUT / "teacher-test.jsonl", complete=True))
    candidates = [dict(row, prompt=prompt(row), teacher=teachers[key(row)], moved=i >= len(train))
                  for i, row in enumerate(rows)]
    selected = [r for r in candidates if r["teacher"]["optimal"]]
    return candidates, selected, test[:128]


def prepare():
    if (RUN / "history.jsonl").exists():
        raise FileExistsError(f"Training history already exists in {RUN}")
    candidates, selected, test = training_data(EXPANDED)
    RUN.mkdir(exist_ok=True, parents=True)
    for baseline in (BASE, REFERENCE):
        baseline.mkdir(exist_ok=True)
        for filename in ("before.jsonl", "config.yaml"):
            shutil.copyfile(ROOT / baseline.name / filename, baseline / filename)
        collect(test, [baseline / "before.jsonl"])
    write(RUN / "candidates.jsonl", candidates)
    write(RUN / "train.jsonl", selected)
    write(RUN / "test.jsonl", test)
    print("Candidates", len(candidates), "selected", len(selected), "moved", sum(r["moved"] for r in selected))


def load():
    from omegaconf import OmegaConf
    from transformers import set_seed
    from picoformer.countdown_grpo import load_model
    cfg = OmegaConf.load(BASE / "config.yaml")
    assert cfg.thinking_budget == BUDGET and cfg.max_completion_length == ANSWER and cfg.nf4
    set_seed(SEED)
    return load_model(cfg, 0)


def evaluate(epoch, batch):
    """Two GPUs may pull from the same queue once training is finished."""
    with (RUN / f"epoch-{epoch}" / "eval.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another worker is evaluating epoch {epoch}")
            return
        test = list(read(RUN / "test.jsonl"))
        path = RUN / f"eval-{epoch}.jsonl"
        if sum(1 for _ in read(path)) == len(test):
            collect(test, [path])
            return
        _evaluate(epoch, batch, test, path)


def _evaluate(epoch, batch, test, path):
    from peft import PeftModel
    from picoformer.countdown_evaluate import thinking_examples
    model, tok = load()
    model = PeftModel.from_pretrained(model, RUN / f"epoch-{epoch}").eval()
    done = list(read(path))
    if [key(r) for r in done] != [key(r) for r in test[:len(done)]]:
        raise ValueError(f"Unexpected existing rows in {path}")
    start = time.monotonic()
    for i in range(len(done), len(test), batch):
        replies = thinking_examples(model, tok, test[i:i+batch], budget=BUDGET,
                                    answer_tokens=ANSWER, greedy=True,
                                    prompt_fn=prompt, prediction_fn=prediction)
        for reply in replies:
            del reply["trace"], reply["raw"]
        done.extend(replies)
        write(path, done)
        print(epoch, len(done), "/", len(test), "optimal", sum(r["optimal"] for r in done),
              "elapsed", round(time.monotonic() - start), flush=True)
    collect(test, [path])


def encode(tok, pair):
    """Align logits to the generated reply only. Mask the forced closing delimiter."""
    row = pair["teacher"]
    rendered = tok.apply_chat_template(
        [dict(role="user", content=pair["prompt"])],
        add_generation_prompt=True, enable_thinking=True, tokenize=False,
    )
    prefix = tok.encode(rendered, add_special_tokens=False)
    trace, closing, answer = row["raw"].partition("</think>")
    if not closing or answer.strip() != row["answer"].strip():
        raise ValueError(f"Answer mismatch for {key(row)}")
    reasoning = tok.encode(trace, add_special_tokens=False)
    delimiter = tok.encode(closing, add_special_tokens=False)
    final = tok.encode(answer, add_special_tokens=False)
    if len(delimiter) != 1 or not reasoning or not final:
        raise ValueError(f"Unexpected thinking or answer format for {key(row)}")
    if row["finished"]:
        final.append(tok.eos_token_id)
    sequence = prefix + reasoning + delimiter + final
    labels = reasoning + ([-100] * len(delimiter) if row["forced_close"] else delimiter) + final
    return sequence[:-1], len(prefix) - 1, labels, len(final)


def sequence_logps(model, encoded):
    """Compute full-vocabulary log probabilities in chunks to bound activation memory."""
    import torch
    from torch.utils.checkpoint import checkpoint

    tokens, offset, labels, answer_length = encoded
    x = torch.tensor([tokens], device="cuda")
    y = torch.tensor(labels, device="cuda")
    hidden = model.get_base_model().model(input_ids=x, use_cache=False).last_hidden_state[0, offset:]
    head = model.get_output_embeddings()

    def logp(h, target):
        return -torch.nn.functional.cross_entropy(head(h).float(), target, reduction="none")

    chunks = []
    for h, target in zip(hidden.split(256), y.split(256), strict=True):
        if torch.is_grad_enabled():
            chunks.append(checkpoint(logp, h, target, use_reentrant=False))
        else:
            chunks.append(logp(h, target))
    scores = torch.cat(chunks)
    return scores, answer_length


def learning_rate(step, steps):
    return PEAK_LR * min(step / 5, 0.55 + 0.45 * math.cos(math.pi * step / steps))


def new_adapter():
    """Identical NF4 base, trainable projections and optimizer for both SFT objectives."""
    import torch
    from peft import get_peft_model, LoraConfig

    model, tok = load()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "in_proj_qkv", "out_proj"],
    ))
    model.train()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    return model, tok, params, optimizer


def fit():
    import torch

    if (RUN / "history.jsonl").exists():
        raise FileExistsError("Training history exists. Use a fresh directory for a new run.")
    model, tok, params, optimizer = new_adapter()
    records = [encode(tok, r) for r in read(RUN / "train.jsonl")]
    rng = random.Random(SEED)
    batch = BATCH_SIZE
    steps = math.ceil(len(records) / batch) * EPOCHS
    print(len(records), "examples", steps, "steps")
    start = time.monotonic()
    history = []
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(records)
        for i in range(0, len(records), batch):
            step = len(history) + 1
            lr = learning_rate(step, steps)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            chunk = records[i:i+batch]
            metrics = []
            for example in chunk:
                with torch.autocast("cuda", torch.bfloat16):
                    scores, length = sequence_logps(model, example)
                    final = -scores[-length:].mean()
                    rationale = -scores[:-(length+1)].mean()
                    loss = 0.9 * rationale + 0.1 * final
                (loss / len(chunk)).backward()
                metrics.append(torch.stack([loss, final, rationale]).detach())
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            avg, answer_loss, trace_loss = torch.stack(metrics).mean(dim=0).tolist()
            history.append(dict(step=step, epoch=epoch, n=len(chunk), loss=avg,
                                trace=trace_loss, answer=answer_loss, norm=norm.item(),
                                lr=lr, seconds=round(time.monotonic()-start, 1),
                                peak_mb=torch.cuda.max_memory_allocated() // 2**20))
            print(json.dumps(history[-1]), flush=True)
            write(RUN / "history.jsonl", history)
        model.save_pretrained(RUN / f"epoch-{epoch}", save_embedding_layers=False)
        (RUN / f"epoch-{epoch}" / "ready").touch()


def encode_direct(tok, row):
    """Supervise just the minimal expression and EOS, after the non-thinking prompt."""
    rendered = tok.apply_chat_template(
        [dict(role="user", content=row["prompt"])],
        add_generation_prompt=True, enable_thinking=False, tokenize=False,
    )
    prefix = tok.encode(rendered, add_special_tokens=False)
    labels = tok.encode(row["solution"], add_special_tokens=False) + [tok.eos_token_id]
    return prefix + labels[:-1], len(prefix) - 1, labels, len(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "eval"))
    parser.add_argument("--epoch", type=int, choices=range(1, EPOCHS+1))
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "train":
        fit()
    else:
        if not args.epoch:
            parser.error("--epoch is required for evaluation")
        evaluate(args.epoch, args.batch)


if __name__ == "__main__":
    main()
