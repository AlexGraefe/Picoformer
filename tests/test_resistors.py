import json
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

from omegaconf import OmegaConf

from picoformer.resistors import (
    assess, curriculum_reward, curriculum_rows, evaluate_expression, evaluation_rows, minimum_size,
    needs_mixed_connections, prediction, prompt, resistor_reward, training_rows,
)
from picoformer.resistors_grpo import rescore, summarize


class ResistorTest(unittest.TestCase):
    def test_example_and_reuse(self):
        values = [100, 1000, 100000]
        self.assertEqual(evaluate_expression("series(1000, parallel(100, 100))", values), (1050, 3))
        self.assertEqual(evaluate_expression(" 1000\n", values), (1000, 1))
        self.assertEqual(evaluate_expression("parallel(100, 100, 100)", values), (Fraction(100, 3), 3))
        self.assertEqual(evaluate_expression("parallel(series(100,100),100)", values), (Fraction(200, 3), 3))

    def test_topology_independent_exactness_and_optimality(self):
        row = dict(available=[100, 200], target="100", minimum=1)
        for expression in ("parallel(200,200)", "series(parallel(100,100),parallel(100,100))"):
            result = prediction(row, expression)
            self.assertTrue(result["exact"])
            self.assertFalse(result["optimal"])
        self.assertTrue(prediction(row, "100")["optimal"])
        self.assertEqual(prediction(row, "200")["relative_error"], 1)
        self.assertEqual(minimum_size(row["available"], 100, 4), 1)
        self.assertEqual(minimum_size(row["available"], Fraction(200, 3), 4), 2)

    def test_mixed_classification_includes_repeated_parts(self):
        row = dict(available=[100, 1000, 100000], target="1050", minimum=3)
        self.assertTrue(needs_mixed_connections(row))
        self.assertFalse(needs_mixed_connections(dict(row, target="300")))
        self.assertFalse(needs_mixed_connections(dict(row, target="100/3")))

    def test_training_split(self):
        test = evaluation_rows(2026, 32)
        held_out = {tuple(row["available"]) for row in test}
        rows = training_rows(2026, 2048, test)
        self.assertEqual(len(rows), 2048)
        self.assertEqual(rows, training_rows(2026, 2048, test))
        self.assertEqual(len({(tuple(r["available"]), r["target"]) for r in rows}), len(rows))
        for row in rows:
            self.assertEqual(set(row), {"available", "target"})
            self.assertNotIn(tuple(row["available"]), held_out)
            self.assertGreater(Fraction(row["target"]), 0)

    def test_reward_prioritizes_accuracy_then_cost(self):
        values = [99, 100, 200]

        def score(expr):
            return assess(expr, values, "100", 16)["reward"]

        self.assertLess(score("parallel(100,300)"), 0)
        self.assertLess(score("series(100)"), 0)
        self.assertEqual(score("200"), 0.5)
        self.assertLess(score("200"), score("parallel(200,series(99,99))"))
        self.assertLess(score("99"), score("parallel(200,series(99,99))"))
        self.assertLess(score("99"), score("parallel(200,200)"))
        self.assertLess(score("parallel(200,200)"), score("100"))
        self.assertGreater(score("parallel(200,200)"), score("series(parallel(100,100),parallel(100,100))"))
        self.assertGreater(assess("parallel(100,100,100)", [100], "100/3", 3)["reward"], 2)

    def test_curriculum(self):
        test = evaluation_rows(2026, 32)
        held_out = {tuple(r["available"]) for r in test}
        for mixed in (0, 1):
            rows = curriculum_rows(123, 32, test, [0, 0, 0, 1], mixed)
            for row in rows:
                self.assertEqual(row["minimum"], 5)
                self.assertEqual(len(row["components"]), 5)
                self.assertEqual(needs_mixed_connections(row), bool(mixed))
                self.assertNotIn(tuple(row["available"]), held_out)
                self.assertEqual(prompt(row), prompt(dict(available=row["available"], target=row["target"])))

    def test_partial_credit(self):
        answers = ["invalid", "100", "series(100,100)", "series(150,150,100)", "parallel(800,800)"]
        metrics = {}
        rewards = curriculum_reward(
            ["</think>" + s for s in answers], [[100,150,200,800]] * 5, ["400"] * 5,
            [[200,200]] * 5, log_metric=metrics.__setitem__,
        )
        self.assertEqual(rewards, sorted(set(rewards)))
        self.assertEqual(rewards[-1], 2)
        self.assertEqual(metrics, dict(valid_rate=0.8, solve_rate=0.4, optimal_rate=0.2))

    def test_trl_reward_scores_only_final_expression(self):
        metrics = {}
        rewards = resistor_reward(
            ["junk</think>100", "100</think>200", "100", "</think>series(100,100)"],
            [[100, 200]] * 4, ["100"] * 4, max_resistors=1, log_metric=metrics.__setitem__,
        )
        self.assertEqual(rewards, [2.5, 0.5, -1.0, -1.0])
        self.assertEqual(metrics, {"valid_rate": 0.5, "solve_rate": 0.25})

    def test_strict_bounded_grammar(self):
        for expression in (
            "", "0", "0100", "-100", "100.0", "100+100", "200", "parallel(100,300)",
            "series(100)", "series()", "series(100,)", "series(100,,100)", "parallel(100 100)",
            "Series(100,100)", "parallel(100,100", "series(100,100))", "100\n100", "100 # hi",
            "100 Ohm", "eval(100)", "__import__('os')", "series(" * 10000, "series(100,100,100)",
        ):
            with self.subTest(expression=expression[:32]), self.assertRaises(ValueError):
                evaluate_expression(expression, [100], max_resistors=2)
        self.assertEqual(evaluate_expression("series(100,100)", [100], max_resistors=2), (200, 2))

    def test_benchmark(self):
        rows = evaluation_rows(2026, 32)
        self.assertEqual(evaluation_rows(2026, 32), rows)
        self.assertEqual(len({tuple(row["available"]) for row in rows}), 128)
        self.assertEqual(Counter((r["minimum"], "/" in r["target"]) for r in rows),
                         {(size, fractional): 16 for size in range(2, 6) for fractional in (True, False)})
        for row in rows:
            self.assertEqual(set(row), {"available", "target", "minimum"})
            self.assertEqual(prompt(row), prompt(dict(available=row["available"], target=row["target"])))
            # Independently build up to the claimed minimum, including the final level.
            levels = [set(), set(map(Fraction, row["available"]))]
            for n in range(2, row["minimum"] + 1):
                levels.append({r for i in range(1, n) for a in levels[i] for b in levels[n - i]
                               for r in (a + b, 1 / (1 / a + 1 / b))})
            target = Fraction(row["target"])
            self.assertIn(target, levels[-1])
            self.assertFalse(any(target in level for level in levels[:-1]))

    def test_metrics_include_invalid_in_denominator(self):
        row = dict(available=[100, 101], target="200", minimum=2, forced_close=False)
        results = [prediction(row, expr) for expr in ("series(100,100)", "series(101,101)", "200")]
        self.assertEqual(summarize(results)["all"], dict(
            n=3, valid=2, within_1pct=2, exact=1, optimal=1, forced_close=0, median_valid_error=0.005))
        groups = summarize(results)["by_size_and_connection"]["2"]
        self.assertEqual(groups["unmixed"], summarize(results)["all"])
        self.assertEqual(groups["mixed"]["n"], 0)

    def test_rescore_recomputes_scores_and_checks_problem_order_and_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "before.jsonl"
            cfg = OmegaConf.create(dict(seed=42, eval_per_size=2, max_resistors=16))
            OmegaConf.save(cfg, path.parent / "config.yaml")
            lines = [json.dumps(dict(row, answer="invalid", exact=True, forced_close=False))
                     for row in evaluation_rows(cfg.seed, cfg.eval_per_size)]
            path.write_text("\n".join(lines))
            self.assertEqual(rescore(path)["all"]["exact"], 0)
            for bad in (lines[:-1], lines[::-1], lines + lines):
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    rescore(path)
