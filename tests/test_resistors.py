import json
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

from omegaconf import OmegaConf

from picoformer.resistors import (
    assess, curriculum_reward, curriculum_rows, evaluate_expression, evaluation_rows, minimum_size,
    needs_mixed_connections, prediction, prompt, resistor_reward, training_rows,
)
from picoformer.resistors_grpo import rescore, summarize, training_reward
from picoformer.resistors_replay import DEFAULT_CONFIG, prepare, stages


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

    def test_efficiency_only_for_optimal(self):
        cfg = OmegaConf.create(dict(train_thinking_budget=4, max_resistors=16, efficiency_bonus=.2,
                                    training=dict(num_generations=4), part_weight=.3, record_rollouts=True))
        tokenizer = Mock()
        tokenizer.convert_tokens_to_ids.return_value = 7
        with tempfile.TemporaryDirectory() as tmp:
            fn = training_reward(cfg, tokenizer, Path(tmp))
            rewards = fn(["</think>series(100,100)"] * 2 + ["</think>100", "</think>series(50,50,100)"],
                         [[50, 100]] * 4, ["200"] * 4, components=[[100, 100]] * 4, minimum=[2] * 4,
                         completion_ids=[[1, 7], [1, 2, 3, 4, 7], [1, 7], [1, 7]])
            self.assertEqual(rewards[:2], [2.2, 2.0])
            self.assertLess(rewards[2], 1)
            self.assertEqual(rewards[3], 1.5)
            stats = json.loads((Path(tmp) / "rollouts.jsonl").read_text())
            self.assertEqual((stats["optimal"], stats["forced"], stats["tokens"]), (2, 1, 7))

    def test_replay_chain(self):
        adapter = None
        plan = []
        for folder, cfg in stages(Path("replay")):
            self.assertEqual(cfg.get("initial_adapter"), adapter)
            self.assertEqual((cfg.thinking_budget, cfg.train_thinking_budget), (512, 512))
            self.assertEqual((cfg.seed, cfg.eval_per_size), (2026, 32))
            self.assertEqual(cfg.max_completion_length, 192)
            self.assertTrue(cfg.mask_forced_close)
            self.assertEqual(cfg.get("efficiency_bonus", 0), 0)
            t = cfg.training
            self.assertEqual((t.scale_rewards, t.num_generations, t.beta, t.temperature), ("group", 4, .005, 1.1))
            self.assertEqual((t.lr_scheduler_type, t.warmup_steps), ("cosine", .05))
            plan.append((cfg.train_size, t.max_steps, t.learning_rate, cfg.train_seed))
            adapter = str(folder / "adapter")
        self.assertEqual(plan, [(6000, 600, 5e-5, 8101), (10000, 1000, 4e-5, 8102), (15000, 1500, 3e-5, 8103)])

    def test_stratified_preflight(self):
        cfg = OmegaConf.load(DEFAULT_CONFIG)
        for stage in cfg.stages.values():
            stage.training.max_steps = 20
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "short.yaml"
            OmegaConf.save(cfg, config)
            root = Path(tmp) / "run"
            prepare(root, config)
            with self.assertRaises(FileExistsError):
                prepare(root, config)
            validation = evaluation_rows(2026, 32)
            self.assertEqual(json.loads((root / "validation.json").read_text()), validation)
            reserved = {tuple(r["available"]) for r in validation}
            used = []
            for folder, stage in stages(root, config):
                rows = json.loads(folder.with_suffix(".json").read_text())
                c = stage.curriculum
                self.assertEqual(rows, curriculum_rows(stage.train_seed, 200, validation, excluded=used, **c))
                sizes = Counter(row["minimum"] for row in rows)
                self.assertEqual([sizes[n] for n in range(2, 6)], [2 * w for w in c.weights])
                self.assertEqual(sum("/" not in r["target"] for r in rows), round(200 * c.integer_fraction))
                self.assertEqual(sum(map(needs_mixed_connections, rows)), round((200 - sizes[2]) * c.mixed_fraction))
                for row in rows:
                    self.assertNotIn(tuple(row["available"]), reserved)
                    self.assertEqual(row["minimum"], len(row["components"]))
                    self.assertEqual(row["minimum"], minimum_size(row["available"], Fraction(row["target"]), 5))
                    self.assertEqual(prompt(row), prompt({k: row[k] for k in ("available", "target")}))
                used.extend(rows)
            self.assertEqual(len({prompt(row) for row in used}), 600)

    def test_exclude_previous_problems_even_with_same_seed(self):
        args = (5, 40, [], [1, 0, 0, 0], 1, 0)
        first = curriculum_rows(*args, stratified=True)
        second = curriculum_rows(*args, stratified=True, excluded=first)
        self.assertTrue(set(map(prompt, first)).isdisjoint(map(prompt, second)))
        self.assertFalse(any(map(needs_mixed_connections, second)))

    def test_precision_recipe(self):
        cfg = OmegaConf.load(DEFAULT_CONFIG)
        tokenizer = Mock()
        tokenizer.convert_tokens_to_ids.return_value = 7
        # Two 200s in series and two 800s in parallel both attain 400.
        answers = ["series(200,200)", "parallel(800,800)", "series(100,100,200)", "invalid",
                   "series(200,160)", "series(200,200,200)", "800", "series(200,200)"]
        with tempfile.TemporaryDirectory() as tmp:
            reward = training_reward(cfg, tokenizer, Path(tmp))
            scores = reward(["</think>" + s for s in answers], [[100, 160, 200, 800]] * 8, ["400"] * 8,
                            components=[[200, 200]] * 8, minimum=[2] * 8,
                            completion_ids=[[7]] * 7 + [[1] * 512 + [7]])
        self.assertEqual(scores[:4], [2, 2, 1.5, -.25])
        self.assertAlmostEqual(scores[4], .4 * (.65 / 6 + .25 * .5 + .10))
        self.assertAlmostEqual(scores[5], .4 * (.65 * 0.3010299956639812 / 6 + .25 * 4 / 5))
        self.assertEqual(scores[6:], [0, 2])

    def test_exact_error_threshold(self):
        # Both errors round to the same float, only one is within the inclusive bound.
        target = 10 ** 20
        values = [101 * target // 100, 101 * target // 100 + 1]
        row = dict(available=values, target=str(target), minimum=2, forced_close=False)
        results = [prediction(dict(row, trace_tokens=i), str(v)) for i, v in enumerate(values)]
        self.assertEqual(results[0]["relative_error"], results[1]["relative_error"])
        self.assertEqual(summarize(results)["all"]["within_1pct"], 1)
        self.assertEqual(summarize(results)["mean_thinking_tokens"], .5)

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

    def test_published_answers_rescore_at_their_declared_budgets(self):
        root = Path(__file__).resolve().parents[1] / "docs" / "resistors-results"
        scores = {
            "zero-shot": (512, 39), "nine-stage": (512, 92), "fundamentals": (512, 69),
            "composition": (512, 76), "complex": (512, 83), "horizon-1024/final": (1024, 87),
            "horizon-4096/final": (4096, 92), "horizon-4096/zero-shot": (4096, 78),
            "horizon-1024/nine-stage": (1024, 97), "horizon-4096/nine-stage": (4096, 98),
            "continuation-1024/partial-16": (1024, 95), "continuation-1024/partial-32": (1024, 93),
            "continuation-1024/partial-48": (1024, 93), "continuation-1024/exact-12": (1024, 97),
            "continuation-1024/exact-24": (1024, 96),
        }
        for name, (budget, expected) in scores.items():
            path = root / f"{name}.jsonl"
            with self.subTest(name=name):
                cfg = OmegaConf.load(path.parent / "config.yaml")
                self.assertEqual((cfg.seed, cfg.thinking_budget, cfg.max_completion_length), (2026, budget, 192))
                report = rescore(path)
                self.assertEqual((report["all"]["n"], report["all"]["optimal"]), (128, expected))
                self.assertLessEqual(report["mean_thinking_tokens"], budget)

    def test_rescore_rejects_thinking_length_outside_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "after.jsonl"
            cfg = OmegaConf.create(dict(seed=42, eval_per_size=1, max_resistors=16, thinking_budget=512))
            OmegaConf.save(cfg, path.parent / "config.yaml")
            for length in (-1, 513):
                rows = [dict(r, answer="invalid", trace_tokens=length, forced_close=True)
                        for r in evaluation_rows(cfg.seed, cfg.eval_per_size)]
                path.write_text("\n".join(map(json.dumps, rows)))
                with self.assertRaisesRegex(ValueError, "budget"):
                    rescore(path)
