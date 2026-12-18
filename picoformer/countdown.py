"""Solvable Countdown problems and a bounded exact-arithmetic reward for TRL."""

from __future__ import annotations

import random
import re
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement
from statistics import mean

PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2}


@lru_cache(maxsize=8192)
def reachable(numbers: tuple[int, ...]) -> frozenset[int]:
    """Enumerate positive integer results, keeping no expressions or solution traces."""
    if len(numbers) == 1:
        return frozenset(numbers)
    results = set()
    # Split the leaves of a binary expression. Always put the first on the left
    # to visit each unordered partition once, then try both operand orders.
    for mask in range(1, (1 << len(numbers)) - 1, 2):
        left = tuple(x for i, x in enumerate(numbers) if mask & (1 << i))
        right = tuple(x for i, x in enumerate(numbers) if not mask & (1 << i))
        for a in reachable(left):
            for b in reachable(right):
                results.update((a + b, a * b))
                if a != b:
                    results.add(abs(a - b))
                if a % b == 0:
                    results.add(a // b)
                if b % a == 0:
                    results.add(b // a)
    return frozenset(results)


def make_splits(seed: int, train_per_size: int, eval_per_size: int, train_max_numbers=(20, 20)) -> dict[str, list[dict]]:
    """Reserve evaluation multisets first, independently of the training budget."""
    if min(train_per_size, eval_per_size) < 1:
        raise ValueError("Split sizes must be positive")
    splits = {"train": [], "test": [], "hard": []}
    for size in (3, 4, 5):
        rng = random.Random(seed + size)
        pool = list(combinations_with_replacement(range(1, 21), size))
        rng.shuffle(pool)
        counts = [("test", eval_per_size), ("train", train_per_size)] if size < 5 else [("hard", eval_per_size)]
        for split, count in counts:
            if split == "train" and train_max_numbers[size - 3] > 20:
                upper = train_max_numbers[size - 3]
                pool.extend(values for values in combinations_with_replacement(range(1, upper + 1), size)
                            if values[-1] > 20)
                rng.shuffle(pool)
            for _ in range(count):
                while pool:
                    values = pool.pop()
                    targets = sorted(x for x in reachable(values) if 10 <= x <= 99)
                    if targets:
                        break
                else:
                    raise ValueError(f"Too many distinct problems requested for {size} operands")
                numbers = list(values)
                rng.shuffle(numbers)
                splits[split].append({"numbers": numbers, "target": rng.choice(targets)})
    return splits


def prompt(problem: dict) -> str:
    values = ", ".join(map(str, problem["numbers"]))
    return (
        f"Make {problem['target']} using the numbers {values}. Use each given number exactly once. "
        "Only +, -, *, / and parentheses are allowed. "
        "Reply with just the arithmetic expression, without an equals sign or explanation."
    )


def evaluate_expression(expression: str, numbers: list[int]) -> Fraction:
    """Parse only decimal operands, binary arithmetic and parentheses. Never run model code."""
    if len(expression) > 256 or not re.fullmatch(r"[0-9+*/() \t\r\n-]+", expression):
        raise ValueError("Invalid expression")
    tokens = iter(re.findall(r"[0-9]+|[^\s]", expression))
    token = next(tokens, None)
    remaining = numbers.copy()

    def advance() -> None:
        nonlocal token
        token = next(tokens, None)

    def parse(min_precedence: int = 0) -> Fraction:
        if token == "(":
            advance()
            value = parse()
            if token != ")":
                raise ValueError("Missing closing parenthesis")
            advance()
        elif token and token.isdecimal() and not token.startswith("0"):
            operand = int(token)
            remaining.remove(operand)
            value = Fraction(operand)
            advance()
        else:
            raise ValueError("Expected a positive integer or parenthesis")

        # A higher minimum on the right makes operators of equal precedence left-associative.
        while (precedence := PRECEDENCE.get(token, -1)) >= min_precedence:
            op = token
            advance()
            rhs = parse(precedence + 1)
            if op == "+":
                value += rhs
            elif op == "-":
                value -= rhs
            elif op == "*":
                value *= rhs
            else:
                value /= rhs
        return value

    result = parse()
    if token is not None or remaining:
        raise ValueError("Extra tokens or unused numbers")
    return result


def score(expression: str, numbers: list[int], target: int) -> float:
    try:
        value = evaluate_expression(expression, numbers)
    except (ValueError, ZeroDivisionError):
        return 0.0
    return 1.0 if value == target else 0.1


def countdown_reward(completions, numbers, target, log_metric=None, *, thinking=False, **kwargs):
    """TRL supplies plain strings for our pre-rendered Qwen chat prompts."""
    if thinking:
        completions = [text.partition("</think>")[2] for text in completions]
    rewards = [score(*row) for row in zip(completions, numbers, target, strict=True)]
    if log_metric is not None:
        log_metric("solve_rate", mean(r == 1.0 for r in rewards))
        log_metric("valid_rate", mean(r > 0 for r in rewards))
    return rewards
