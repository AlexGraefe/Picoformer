"""Generate and validate Qwen teacher replies for no-tool resistor distillation."""
import argparse
import fcntl
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from picoformer.resistors import (
    VALUES, evaluation_rows, minimum_size, prediction, prompt, sample_target,
)

ROOT = Path("outputs/resistors")
OUT = Path("/data/picoformer/resistors/distill-4096")
TEACHER = "/data/models/Qwen3.6-27B-UD-Q4_K_XL.gguf"
SEED = 2026
BUDGET = 4096
ANSWER = 192


def topology(row):
    """Classify by existence of pure optimal solutions, independently of predictions."""
    target = Fraction(row["target"])
    parts = list(combinations_with_replacement(row["available"], row["minimum"]))
    if any(sum(p) == target for p in parts):
        return "series"
    if any(sum(Fraction(1, v) for v in p) == 1 / target for p in parts):
        return "parallel"
    return "mixed"


def sample_train(rng, pool, per_size, existing=()):
    train = []
    seen = {(tuple(r["available"]), Fraction(r["target"])) for r in existing}
    for n in range(2, 6):
        for i in range(per_size):
            while True:
                values = rng.choice(pool)
                target = sample_target(rng, values, n)
                if (target.denominator == 1) != (i % 2 == 0) or (values, target) in seen:
                    continue
                if minimum_size(values, target, n) == n:
                    seen.add((values, target))
                    train.append(dict(available=list(values), target=str(target), minimum=n))
                    break
    rng.shuffle(train)
    return train


def problems():
    test = evaluation_rows(SEED, 32)
    reserved = {tuple(r["available"]) for r in test}
    pool = sorted(set(combinations(VALUES, 3)) - reserved)
    rng = random.Random(SEED + 4096)
    train = sample_train(rng, pool, 250)
    for row in train + test:
        row["topology"] = topology(row)
    # Keep the original benchmark as the first 128; give rare cells more support.
    pool = sorted(set(pool) - {tuple(row["available"]) for row in train})
    for n in range(2, 6):
        quotas = (32, 32, 0) if n == 2 else (20, 19, 25)
        for kind, quota in zip(("series", "parallel", "mixed"), quotas, strict=True):
            have = sum(r["minimum"] == n and r["topology"] == kind for r in test)
            for _ in range(have, quota):
                while True:
                    values = rng.choice(pool)
                    parts = [rng.choice(values) for _ in range(n)]
                    if kind == "series":
                        target = Fraction(sum(parts))
                    elif kind == "parallel":
                        target = 1 / sum(Fraction(1, v) for v in parts)
                    else:
                        target = sample_target(rng, values, n)
                    row = dict(available=list(values), target=str(target), minimum=n)
                    if minimum_size(values, target, n) == n and topology(row) == kind:
                        test.append(dict(row, topology=kind))
                        pool.remove(values)
                        break
    return train, test


def extra_problems(train, test):
    """Keep the original split fixed and exclude all 256 evaluation triples."""
    reserved = {tuple(r["available"]) for r in test}
    pool = sorted(set(combinations(VALUES, 3)) - reserved)
    rows = sample_train(random.Random(SEED + 4097), pool, 750, train)
    return [dict(row, topology=topology(row)) for row in rows]


def read(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    tmp.replace(path)


def request(endpoint, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request("http://127.0.0.1:18127/" + endpoint, data=data,
                  headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=3600) as response:
        return json.load(response)


def teacher_reply(row):
    reply = request("v1/chat/completions", dict(
        model=TEACHER, messages=[dict(role="user", content=prompt(row))],
        temperature=0, seed=SEED, thinking_budget_tokens=BUDGET,
        max_tokens=BUDGET + ANSWER + 3, chat_template_kwargs={"enable_thinking": True},
        return_tokens=True, verbose=True, stream=False,
    ))
    choice = reply["choices"][0]
    message = choice["message"]
    tokens = reply["__verbose"]["tokens"]
    cutoff = tokens.index(248069)  # Qwen </think>
    if cutoff > BUDGET:
        raise ValueError(f"Unexpected teacher cutoff {cutoff}")
    return dict(prediction(row, message.get("content") or ""),
                raw=reply["__verbose"]["content"], trace_tokens=cutoff,
                forced_close=cutoff >= BUDGET - 1, finished=choice["finish_reason"] == "stop")


def key(row):
    return tuple(row["available"]), row["target"]


def validate(rows, path, *, complete=False):
    expected = {key(r): r for r in rows}
    done = {}
    for r in read(path):
        k = key(r)
        if k not in expected or k in done:
            raise ValueError(f"Unexpected or duplicate row in {path}: {k}")
        checked = prediction(expected[k], r["answer"])
        if any(r[field] != checked[field] for field in checked):
            raise ValueError(f"Saved result failed rescoring: {k}")
        if not 0 <= r["trace_tokens"] <= BUDGET:
            raise ValueError(f"Invalid token count for {k}")
        if r["raw"].partition("</think>")[2].strip() != r["answer"].strip():
            raise ValueError(f"Final answer mismatch: {k}")
        done[k] = r
    if complete and len(done) != len(expected):
        raise ValueError(f"Incomplete dataset: {len(done)} of {len(expected)}")
    return done


def teacher(rows, name="teacher"):
    if request("v1/models")["data"][0]["id"] != TEACHER:
        raise ValueError("Check teacher model")
    path = OUT / f"{name}.jsonl"
    with path.open("a") as stream, ThreadPoolExecutor(max_workers=16) as pool:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = validate(rows, path)
        print(f"Verified {len(done)} replies. Generating {len(rows)-len(done)} more.", flush=True)
        jobs = [pool.submit(teacher_reply, r) for r in rows if key(r) not in done]
        for i, job in enumerate(as_completed(jobs), len(done) + 1):
            result = job.result()
            print(json.dumps(result), file=stream, flush=True)
            os.fsync(stream.fileno())
            print(i, result["topology"], result["minimum"], result["optimal"], result["trace_tokens"], flush=True)
    validate(rows, path, complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "teacher", "extend", "extra"])
    args = parser.parse_args()
    if not Path("/data").is_mount() or not OUT.resolve().is_relative_to("/data"):
        raise RuntimeError("The /data volume must be mounted for distillation.")
    OUT.mkdir(parents=True, exist_ok=True)
    train, test = problems()
    if args.stage == "prepare":
        write(OUT / "train.jsonl", train)
        write(OUT / "test.jsonl", test)
    elif args.stage == "teacher":
        teacher(train)
    elif args.stage == "extend":
        teacher(test[128:], "teacher-test")
    elif args.stage == "extra":
        if train != list(read(OUT / "train.jsonl")) or test != list(read(OUT / "test.jsonl")):
            raise ValueError("Original split differs from the saved dataset")
        validate(train, OUT / "teacher.jsonl", complete=True)
        validate(test[128:], OUT / "teacher-test.jsonl", complete=True)
        rows = extra_problems(train, test)
        path = OUT / "train-extra.jsonl"
        if path.exists():
            if list(read(path)) != rows:
                raise ValueError(f"Different expansion already exists at {path}")
        else:
            write(path, rows)
        teacher(rows, "teacher-extra")
        print(f"Validated {len(rows)} additional teacher replies before filtering.")


if __name__ == "__main__":
    main()
