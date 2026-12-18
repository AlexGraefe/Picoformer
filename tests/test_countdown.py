import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from omegaconf import OmegaConf

from picoformer.countdown import countdown_reward, evaluate_expression, make_splits, prompt, reachable, score
from picoformer.countdown_grpo import (
    compare, evaluation_rows, paired_p_value, render, rescore, training_options, write_json,
)


class CountdownTest(unittest.TestCase):
    def test_exact_arithmetic(self):
        for expression, numbers, expected in [
            ("8 / (3 - 8 / 3)", [3, 8, 8, 3], 24),
            (" (1-3) * (2-5) ", [3, 1, 5, 2], 6),
            ("20/5/2", [20, 2, 5], 2),
            ("10-2-3", [10, 3, 2], 5),
            ("10 - 2*3", [10, 3, 2], 4),
            ("2 + 1 / 3", [1, 2, 3], Fraction(7, 3)),
        ]:
            with self.subTest(expression=expression):
                original = numbers.copy()
                self.assertEqual(evaluate_expression(expression, numbers), expected)
                self.assertEqual(numbers, original)

    def test_invalid_is_never_rewarded(self):
        for expression in [
            "", "6", "1 + 5", "2 * 3", "1+1+1+3", "1+2+3+0", "12/3",
            "1 2 + 3", "1 + 02 + 3", "+1+2+3", "1--2+3", "(1+2)3",
            "1.0+2+3", "1e0+2+3", "1+2**3", "1+2//3", "1+2^3", "1+2%3",
            "1+2+3=6", "1+2+3 # ok", "1+2+3\n1+2+3", "1+2+3)", "(1+2+3",
            "__import__('os')", "1+2+3 or 6", "(" * 256 + "1+2+3" + ")" * 256,
        ]:
            with self.subTest(expression=expression):
                self.assertEqual(score(expression, [1, 2, 3], 6), 0.0)
        self.assertEqual(score("5 / (3 - 3)", [5, 3, 3], 5), 0.0)
        self.assertEqual(score("2+2+3", [2, 3, 3], 7), 0.0)
        self.assertEqual(score("2+2+3", [2, 2, 3], 7), 1.0)

    def test_trl_batch_and_metrics(self):
        metrics = {}
        rewards = countdown_reward(
            completions=["2*3+1", "(1+2)*3", "9"], numbers=[[1, 2, 3]] * 3,
            target=[7, 7, 9], prompts=[""] * 3, log_metric=metrics.__setitem__,
        )
        self.assertEqual(rewards, [1.0, 0.1, 0.0])
        self.assertEqual(metrics, {"solve_rate": 1 / 3, "valid_rate": 2 / 3})

    def test_thinking_reward(self):
        completions = ["reasoning</think>\n(3+3)+8", "3+3+8", "reasoning</think>wrong"]
        self.assertEqual(countdown_reward(completions, [[3, 3, 8]] * 3, [14] * 3, thinking=True),
                         [1.0, 0.0, 0.0])

    def test_expanded_training_pool(self):
        splits = make_splits(2026, 1600, 16, [25, 24])
        self.assertEqual(splits["test"], make_splits(2026, 4, 16)["test"])
        keys = {tuple(sorted(row["numbers"])) for row in splits["train"] + splits["test"]}
        self.assertEqual(len(keys), 3232)

    def test_default_splits(self):
        cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "config/countdown.yaml")
        splits = make_splits(cfg.seed, cfg.train_per_size, cfg.eval_per_size)
        self.assertEqual(len(splits["train"]), 2 * cfg.train_per_size)
        self.assertEqual(len(splits["test"]), 2 * cfg.eval_per_size)
        self.assertEqual(len(splits["hard"]), cfg.eval_per_size)
        seen = set()
        for split, rows in splits.items():
            for row in rows:
                self.assertEqual(set(row), {"numbers", "target"})
                key = tuple(sorted(row["numbers"]))
                self.assertIn(len(key), (5,) if split == "hard" else (3, 4))
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertIn(row["target"], reachable(key))
                self.assertTrue(10 <= row["target"] <= 99)
        self.assertEqual(splits["test"], make_splits(cfg.seed, 4, cfg.eval_per_size)["test"])
        self.assertEqual(reachable((2, 6)), {8, 12, 4, 3})

    def test_render_chat(self):
        class Tokenizer:
            def apply_chat_template(inner, messages, **kwargs):
                self.assertEqual(messages, [{"role": "user", "content": prompt(problem)}])
                self.assertEqual(kwargs, {"add_generation_prompt": True, "enable_thinking": False, "tokenize": False})
                return messages[0]["content"]

        problem = {"numbers": [3, 3, 8], "target": 14}
        rendered = render(Tokenizer(), problem)
        self.assertIn("3, 3, 8", rendered)
        self.assertIn("14", rendered)

    def test_rollout_budget(self):
        cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "config/countdown.yaml")
        for world in (2, 1):
            options = training_options(cfg.training, world)
            local = options["per_device_train_batch_size"] * options["gradient_accumulation_steps"]
            self.assertEqual(local * world, 32)
            self.assertEqual(local * world // options["num_generations"], 8)
        with self.assertRaisesRegex(ValueError, "GPU count"):
            training_options(cfg.training, 3)
        cfg.training.num_generations = 3
        with self.assertRaisesRegex(ValueError, "groups"):
            training_options(cfg.training, 2)

    def test_paired_metrics(self):
        before = [
            {"split": "hard" if size == 5 else "test", "numbers": list(range(1, size + 1)),
             "target": i + 10, "solved": i == 1, "valid": True}
            for i, size in enumerate([3, 4, 4, 5])
        ]
        after = [dict(row, solved=i in (0, 2)) for i, row in enumerate(before)]
        report = compare(before, after)
        self.assertEqual(report["test"]["gains"], 2)
        self.assertEqual(report["test"]["losses"], 1)
        self.assertEqual(report["test"]["delta_pp"], 100 / 3)
        self.assertEqual(report["test_3"]["accuracy_after"], 1)
        self.assertEqual(report["hard"]["accuracy_after"], 0)
        self.assertEqual(report["hard"]["valid_after"], 1)
        with self.assertRaises(ValueError):
            compare(before, after[::-1])
        with self.assertRaises(ValueError):
            compare(before, after[:-1])

    def test_paired_significance(self):
        self.assertEqual(paired_p_value(0, 0), 1)
        self.assertEqual(paired_p_value(0, 6), 0.03125)
        self.assertEqual(paired_p_value(6, 0), 0.03125)
        self.assertEqual(paired_p_value(5, 1), 14 / 64)

    def test_rescore_checks_problems_and_ignores_saved_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg = {"seed": 12, "train_per_size": 2, "eval_per_size": 3}
            OmegaConf.save(OmegaConf.create(cfg), path / "config.yaml")
            splits = make_splits(**cfg)
            write_json(path / "problems.json", splits)
            rows = [dict(row, answer="wrong", solved=True, valid=True) for row in evaluation_rows(splits)]

            def save_answers(name):
                (path / name).write_text("".join(json.dumps(row) + "\n" for row in rows))

            save_answers("before.jsonl")
            save_answers("after.jsonl")
            self.assertEqual(rescore(path)["test"]["solved_before"], 0)
            rows[0]["target"] += 1
            save_answers("after.jsonl")
            with self.assertRaisesRegex(ValueError, "held-out"):
                rescore(path)
            splits["train"].pop()
            write_json(path / "problems.json", splits)
            with self.assertRaisesRegex(ValueError, "seeded split"):
                rescore(path)
