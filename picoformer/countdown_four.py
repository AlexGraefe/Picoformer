"""Continue Countdown GRPO and score one greedy answer per held-out four-number puzzle."""
import argparse
import json
import random
from itertools import combinations_with_replacement, product
from pathlib import Path

from omegaconf import OmegaConf

from picoformer.countdown import make_splits, reachable, score
from picoformer.countdown_evaluate import thinking_examples
from picoformer.countdown_grpo import load_model, train, training_options, write_json


def evaluate_four(model, tokenizer, rows, budget, output, batch_size=64):
    model.eval()
    solved = valid = forced = tokens = total = 0
    with output.open("x") as stream:
        for i in range(0, len(rows), batch_size):
            replies = thinking_examples(model, tokenizer, rows[i:i + batch_size],
                                        budget=budget, answer_tokens=48, greedy=True)
            for reply in replies:
                print(json.dumps(reply), file=stream)
                solved += reply["solved"]
                valid += reply["valid"]
                tokens += reply["trace_tokens"]
                forced += reply["forced_close"]
                total += 1
            stream.flush()
            print(output, solved, "/", total, flush=True)
    report = dict(solved=solved, n=total, accuracy=solved / total, thinking_budget=budget, greedy=True)
    report.update(valid=valid, mean_thinking=tokens / total, forced_close_rate=forced / total)
    write_json(output.with_suffix(".json"), report)
    return report


def four_rows(problems):
    test = [r for r in problems["test"] if len(r["numbers"]) == 4]
    train = [r for r in problems["train"] if len(r["numbers"]) == 4 and max(r["numbers"]) <= 20]
    held_out = {tuple(sorted(r["numbers"])) for r in test}
    if any(tuple(sorted(r["numbers"])) in held_out for r in train):
        raise ValueError("Overlapping train and evaluation multisets")
    return train, test


def validation_rows(training, test, count=256, seed=512):
    """Reserve new multisets absent from both the prior training run and the test."""
    rng = random.Random(seed)
    used = {tuple(sorted(row["numbers"])) for row in training + test}
    pool = [key for key in combinations_with_replacement(range(1, 21), 4) if key not in used]
    rng.shuffle(pool)
    rows = []
    for key in pool:
        targets = sorted(x for x in reachable(key) if 10 <= x <= 99)
        if targets:
            numbers = list(key)
            rng.shuffle(numbers)
            rows.append(dict(numbers=numbers, target=rng.choice(targets)))
            if len(rows) == count:
                return rows
    raise ValueError("Insufficient unused validation multisets")


def resample_training(training, seed, nonadditive_fraction=0.0):
    """Draw fresh targets and operand orders on training multisets only.

    With the given probability, exclude targets reachable using only + and -.
    No expressions or traces are passed to the trainer.
    """
    if not 0 <= nonadditive_fraction <= 1:
        raise ValueError("nonadditive_fraction must be between zero and one")
    rng = random.Random(seed)
    rows = []
    for row in training:
        key = tuple(sorted(row["numbers"]))
        targets = sorted(x for x in reachable(key) if 10 <= x <= 99)
        if rng.random() < nonadditive_fraction:
            sums = {sum(x * sign for x, sign in zip(key, signs))
                    for signs in product([-1, 1], repeat=len(key))}
            targets = [x for x in targets if x not in sums] or targets
        numbers = list(key)
        rng.shuffle(numbers)
        rows.append(dict(numbers=numbers, target=rng.choice(targets)))
    return rows


def mix_replay(training, stats, seed, fraction):
    """Revisit training puzzles with occasional successes, drawing new rollouts each time."""
    if not 0 <= fraction < 1:
        raise ValueError("Replay fraction must be in [0, 1)")
    allowed = {tuple(sorted(row["numbers"])) for row in training}
    candidates = {}
    for row in stats:
        key = tuple(sorted(row["numbers"]))
        if key not in allowed:
            raise ValueError("Replay contains non-training operands")
        if 0 < row["solved"] <= row["attempts"] / 2:
            candidates[key, row["target"]] = dict(numbers=list(key), target=row["target"])
    rng = random.Random(seed)
    replay = list(candidates.values())
    rng.shuffle(replay)
    fresh = training.copy()
    rng.shuffle(fresh)
    count = min(len(replay), int(len(fresh) * fraction))
    for row in replay[:count]:
        rng.shuffle(row["numbers"])
    total = max(count, round(count / fraction)) if count else len(fresh)
    return replay[:count] + fresh[:total - count]


def rescore_four(cfg, path):
    """Reconstruct the original test set independently and check the decoded replies."""
    # Evaluation multisets are reserved before training, independent of training count.
    _, test = four_rows(make_splits(cfg.seed, 1, cfg.eval_per_size))
    solved = valid = 0
    with path.open() as stream:
        for problem, line in zip(test, stream, strict=True):
            reply = json.loads(line)
            if any(reply[key] != value for key, value in problem.items()):
                raise ValueError("Prediction does not match the seeded four-number test set")
            answer = reply["raw"].partition("</think>")[2]
            if reply["answer"] != answer:
                raise ValueError("Saved answer differs from raw generation")
            reward = score(answer, problem["numbers"], problem["target"])
            solved += reward == 1
            valid += reward > 0
    return dict(solved=solved, valid=valid, n=len(test), accuracy=solved / len(test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/countdown_4b_continue.yaml"))
    parser.add_argument("--adapter", type=Path, help="Override the starting LoRA adapter")
    parser.add_argument("--train-seed", type=int, help="Change rollout and sampler RNGs while keeping the split")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--efficiency-bonus", type=float, help="Maximum bonus for concise exact solutions")
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eval-only", action="store_true")
    mode.add_argument("--untrained", action="store_true", help="Evaluate without a LoRA adapter")
    parser.add_argument("--validation", action="store_true", help="Evaluate on separate validation puzzles")
    mode.add_argument("--max-steps", type=int, help="Override the continuation length for a short run")
    mode.add_argument("--rescore", type=Path, metavar="JSONL", help="Check saved four-number replies on CPU")
    parser.add_argument("--budget", type=int, help="Override the evaluation thinking budget")
    args = parser.parse_args()
    settings = OmegaConf.load(args.config)
    source = Path(settings.source)
    cfg = OmegaConf.merge(OmegaConf.load(source / "config.yaml"), settings)
    if args.rescore:
        print(json.dumps(rescore_four(cfg, args.rescore), indent=2))
        return
    from peft import PeftModel
    from transformers import set_seed

    if args.untrained and args.adapter:
        parser.error("--untrained cannot load an adapter")
    adapter = args.adapter or cfg.get("initial_adapter") or source / "adapter"
    cfg.initial_adapter = None if args.untrained else str(adapter)
    if args.efficiency_bonus is not None:
        cfg.efficiency_bonus = args.efficiency_bonus
    if args.train_seed is not None:
        cfg.train_seed = args.train_seed
    if args.learning_rate is not None:
        cfg.training.learning_rate = args.learning_rate
    if args.budget is not None:
        cfg.eval_thinking_budget = args.budget
    if args.max_steps is not None:
        cfg.training.max_steps = args.max_steps
        cfg.training.warmup_steps = min(cfg.training.warmup_steps, args.max_steps // 10)
    if min(cfg.training.max_steps, cfg.eval_thinking_budget, cfg.eval_batch_size) < 1:
        parser.error("Step count, evaluation thinking budget and batch size must be positive")
    if args.output_dir:
        cfg.output_dir = str(args.output_dir)
    out = Path(cfg.output_dir)
    training, test = four_rows(json.loads((source / "problems.json").read_text()))
    if test != four_rows(make_splits(cfg.seed, 1, cfg.eval_per_size))[1]:
        raise ValueError("Saved evaluation problems differ from the seeded split")
    out.mkdir(parents=True, exist_ok=False)
    cfg.eval_only = args.eval_only or args.untrained
    cfg.validation = args.validation
    if args.validation:
        test = validation_rows(training, test)
    if not cfg.eval_only and cfg.get("resample_targets", False):
        training = resample_training(training, cfg.train_seed, cfg.get("nonadditive_fraction", 0.0))
        if cfg.get("replay_stats"):
            with Path(cfg.replay_stats).open() as stream:
                training = mix_replay(training, map(json.loads, stream), cfg.train_seed, cfg.replay_fraction)
        write_json(out / "training_rows.json", training)
    OmegaConf.save(cfg, out / "config.yaml")
    print(len(training), "train,", len(test), "test")
    set_seed(cfg.seed)
    model, tokenizer = load_model(cfg, 0)
    if cfg.eval_only:
        if cfg.initial_adapter:
            model = PeftModel.from_pretrained(model, cfg.initial_adapter)
    else:
        model, _ = train(model, tokenizer, training, cfg, out, training_options(cfg.training, 1))
        model.gradient_checkpointing_disable()
    output = "validation.jsonl" if args.validation else "after.jsonl"
    evaluate_four(model, tokenizer, test, cfg.eval_thinking_budget, out / output, cfg.eval_batch_size)


if __name__ == "__main__":
    main()
