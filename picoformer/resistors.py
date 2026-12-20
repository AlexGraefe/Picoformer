"""Generate solvable series/parallel synthesis problems and check networks exactly."""

import random
import re
from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from math import log10
from statistics import mean


VALUES = tuple(base * scale for scale in (10, 100, 1000) for base in (10, 15, 22, 33, 47, 68)) + (100000,)


def parallel(a, b):
    return a * b / (a + b)


def sample_target(rng, available, size):
    """Combine random pairs of subnetworks, retaining only their exact resistances."""
    return combine(rng, [rng.choice(available) for _ in range(size)])


def combine(rng, components):
    parts = list(map(Fraction, components))
    while len(parts) > 1:
        a = parts.pop(rng.randrange(len(parts)))
        b = parts.pop(rng.randrange(len(parts)))
        parts.append(a + b if rng.getrandbits(1) else parallel(a, b))
    return parts[0]


def minimum_size(available, target, upper_bound):
    """The generator witnesses upper_bound. Check every possible smaller root split."""
    levels = [set(), set(map(Fraction, available))]
    for n in range(1, upper_bound):
        if n > 1:
            level = set()
            for left in range(1, n // 2 + 1):
                for a in levels[left]:
                    for b in levels[n - left]:
                        level.update((a + b, parallel(a, b)))
            levels.append(level)
        if target in levels[n]:
            return n
    return upper_bound


def needs_mixed_connections(row):
    """Does every minimum-size solution require both connection types?"""
    target = Fraction(row["target"])
    for parts in combinations_with_replacement(row["available"], row["minimum"]):
        if sum(parts) == target or sum(Fraction(1, r) for r in parts) == 1 / target:
            return False
    return True


def evaluation_rows(seed, per_size):
    """Balance by proven minimum size and integer vs fractional target."""
    rng = random.Random(seed)
    rows = []
    seen = set()
    for size in range(2, 6):
        for i in range(per_size):
            for _ in range(1000):
                available = tuple(sorted(rng.sample(VALUES, 3)))
                target = sample_target(rng, available, size)
                if (target.denominator == 1) != (i % 2 == 0) or available in seen:
                    continue
                if minimum_size(available, target, size) == size:
                    rows.append(dict(available=list(available), target=str(target), minimum=size))
                    seen.add(available)
                    break
            else:
                raise ValueError("Could not sample enough distinct evaluation problems")
    rng.shuffle(rows)
    return rows


def training_rows(seed, count, evaluation):
    """Sample unsolved prompts, excluding every held-out set of component values."""
    rng = random.Random(seed)
    held_out = {tuple(row["available"]) for row in evaluation}
    pool = [values for values in combinations(VALUES, 3) if values not in held_out]
    seen = set()
    rows = []
    for _ in range(10 * count):
        available = rng.choice(pool)
        target = sample_target(rng, available, rng.randint(2, 5))
        if (available, target) in seen:
            continue
        seen.add((available, target))
        rows.append(dict(available=list(available), target=str(target)))
        if len(rows) == count:
            return rows
    raise ValueError("Could not sample enough distinct training problems")


def strata(count, weights, mixed_fraction, integer_fraction):
    """Round cumulative quotas so each marginal total is preserved to the nearest row."""
    total = eligible = mixed_total = assigned = 0
    for size, weight in enumerate(weights, 2):
        total += weight
        n = round(count * total / sum(weights)) - assigned
        if size > 2:
            eligible += n
        mixed = round(eligible * mixed_fraction) - mixed_total
        mixed_total += mixed
        for flag, amount in ((False, n - mixed), (True, mixed)):
            integers = round((assigned + amount) * integer_fraction) - round(assigned * integer_fraction)
            assigned += amount
            for i in range(amount):
                yield size, flag, i < integers


def curriculum_rows(seed, count, evaluation, weights, mixed_fraction, integer_fraction=None,
                    *, excluded=(), stratified=False):
    """Sample minimum sizes 2..5, with a controllable mixed share for sizes 3..5.

    Only the training reward sees the sampled multiset. The prompt never receives
    hints about network size, connection types or which components were used.
    """
    if len(weights) != 4 or min(weights) < 0 or sum(weights) <= 0 or not 0 <= mixed_fraction <= 1:
        raise ValueError("Provide four nonnegative size weights and a mixed fraction in [0,1]")
    if integer_fraction is not None and not 0 <= integer_fraction <= 1:
        raise ValueError("integer_fraction must be in [0,1]")
    rng = random.Random(seed)
    held_out = {tuple(row["available"]) for row in evaluation}
    pool = [values for values in combinations(VALUES, 3) if values not in held_out]
    seen = {(tuple(row["available"]), Fraction(row["target"])) for row in excluded}
    rows = []
    if stratified:
        if integer_fraction is None:
            raise ValueError("Stratified sampling requires integer_fraction")
        plan = list(strata(count, weights, mixed_fraction, integer_fraction))
        rng.shuffle(plan)
    for i in range(count):
        if stratified:
            size, mixed, integer = plan[i]
        else:
            size = rng.choices(range(2, 6), weights)[0]
            mixed = size > 2 and rng.random() < mixed_fraction
            integer = None if integer_fraction is None else rng.random() < integer_fraction
        for _ in range(5000):
            available = rng.choice(pool)
            parts = [rng.choice(available) for _ in range(size)]
            target = combine(rng, parts)
            if integer is not None and (target.denominator == 1) != integer:
                continue
            if (available, target) in seen or minimum_size(available, target, size) != size:
                continue
            row = dict(available=list(available), target=str(target), minimum=size, components=sorted(parts))
            if needs_mixed_connections(row) == mixed:
                rows.append(row)
                seen.add((available, target))
                break
        else:
            raise ValueError(f"Could not sample enough unique problems for {size=}, {mixed=}, {integer=}")
    return rows


def prompt(row, max_resistors=16):
    values = ", ".join(map(str, row["available"]))
    return (
        f"Available resistor values: {{{values}}} Ohm\nTarget resistance: {row['target']} Ohm\n"
        "Design a network with exactly the target resistance using as few resistors as possible. "
        f"You may reuse any available value any number of times, up to {max_resistors} resistors total. "
        "Return only one expression. A resistor is its integer value. Combine two or more "
        "expressions using series(...) or parallel(...), separated by commas. Nest freely. "
        "For two resistances A and B, series gives A+B and parallel gives A*B/(A+B). "
        "No units, explanation, or code fences."
    )


def evaluate_expression(expression, available, max_resistors=16):
    """Parse only the network grammar, bounding both nesting and total leaves."""
    if len(expression) > 64 * max_resistors:
        raise ValueError("Expression too long")
    tokens = iter(re.findall(r"[0-9]+|[a-z]+|\S", expression))
    allowed = {str(value) for value in available}
    count = 0

    def parse(depth):
        nonlocal count
        token = next(tokens, None)
        if token in allowed:
            count += 1
            if count > max_resistors:
                raise ValueError("Too many resistors")
            return Fraction(token)
        if token and token.isdecimal():
            raise ValueError("Unavailable resistor")
        if depth >= max_resistors or token not in ("series", "parallel") or next(tokens, None) != "(":
            raise ValueError("Invalid expression")
        value = parse(depth + 1)
        if next(tokens, None) != ",":
            raise ValueError("Expected at least two arguments")
        while True:
            rhs = parse(depth + 1)
            value = value + rhs if token == "series" else parallel(value, rhs)
            sep = next(tokens, None)
            if sep == ")":
                return value
            if sep != ",":
                raise ValueError("Expected comma or closing parenthesis")

    result = parse(1)
    if next(tokens, None) is not None:
        raise ValueError("Extra tokens")
    return result, count


def assess(answer, available, target, max_resistors):
    """Score only the proposed circuit. Component savings matter once exact."""
    try:
        value, count = evaluate_expression(answer, available, max_resistors)
    except ValueError as exc:
        return dict(valid=False, exact=False, relative_error=None, reward=-1.0, error=str(exc))
    target = Fraction(target)
    error = abs(value - target) / target
    reward = 1 / (1 + float(error))
    if not error:
        reward += 1 + 0.5 / count
    return dict(valid=True, resistance=str(value), count=count, relative_error=float(error),
                exact=not error, reward=reward)


def prediction(row, answer, max_resistors=16):
    result = assess(answer, row["available"], row["target"], max_resistors)
    optimal = result["exact"] and result["count"] == row["minimum"]
    return dict(row, answer=answer, optimal=optimal, **result)


def resistor_reward(completions, available, target, *, max_resistors=16, log_metric=None, **kwargs):
    """TRL passes one plain-text completion per rendered thinking prompt."""
    results = [
        assess(text.partition("</think>")[2], values, goal, max_resistors)
        for text, values, goal in zip(completions, available, target, strict=True)
    ]
    if log_metric is not None:
        log_metric("valid_rate", mean(r["valid"] for r in results))
        log_metric("solve_rate", mean(r["exact"] for r in results))
    return [r["reward"] for r in results]


def curriculum_reward(completions, available, target, components, *, max_resistors=16,
                      part_weight=0.25, size_weight=0.0, partial_scale=1.0, log_metric=None, **kwargs):
    """Shape failed attempts by log accuracy and multiset overlap, never penalizing alternate optima."""
    if min(size_weight, part_weight) < 0 or size_weight + part_weight > 1 or not 0 <= partial_scale <= 1:
        raise ValueError("Partial reward weights must be nonnegative and total at most one")
    results, rewards = [], []
    for text, values, goal, parts in zip(completions, available, target, components, strict=True):
        answer = text.partition("</think>")[2]
        result = assess(answer, values, goal, max_resistors)
        results.append(result)
        if not result["valid"]:
            reward = -0.25
        elif result["exact"]:
            reward = 2.0 if result["count"] == len(parts) else 1.5
        else:
            used = Counter(map(int, re.findall(r"[0-9]+", answer)))
            overlap = 2 * (used & Counter(parts)).total() / (result["count"] + len(parts))
            # Each decade of relative error from 100% to 0.0001% earns equal credit.
            precision = min(1.0, max(0.0, -log10(result["relative_error"]) / 6))
            reward = partial_scale * (
                (1 - part_weight - size_weight) * precision + part_weight * overlap
                + size_weight * (len(parts) == result["count"])
            )
        rewards.append(reward)
    if log_metric is not None:
        log_metric("valid_rate", mean(r["valid"] for r in results))
        log_metric("solve_rate", mean(r["exact"] for r in results))
        log_metric("optimal_rate", mean(r["exact"] and r["count"] == len(p)
                                        for r, p in zip(results, components, strict=True)))
    return rewards
