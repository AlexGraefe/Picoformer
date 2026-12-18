import json
import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from picoformer.countdown import make_splits, reachable
from picoformer.countdown_four import four_rows, mix_replay, resample_training, rescore_four, validation_rows
from picoformer.countdown_grpo import efficiency_reward, policy_mask, verified_pairs


class FourNumberTrainingTest(unittest.TestCase):
    def test_compact_bonus_needs_verified_work_and_correctness(self):
        ids = list(range(64)) + [100]
        rewards = efficiency_reward(
            [1, 0.1, 1, 1, 1], [ids, ids, ids, [1] * 64 + [100], [100]], 100, 512, 0,
            compact_bonus=0.25, completions=["2+3=5", "2+3=5", "2+3=6", "2+3=5", "2+3=5"],
            numbers=[[2, 3, 5, 6]] * 5,
        )
        self.assertEqual(rewards, [1.25, 0.1, 1, 1, 1])

    def test_replay_excludes_nontraining_keys_and_keeps_only_prompts(self):
        rows = [dict(numbers=[4, 4, 4, n], target=12 + n) for n in range(1, 5)]
        stats = [dict(row, target=row["target"] + 8, solved=i, attempts=4)
                 for i, row in enumerate(rows)]
        mixed = mix_replay(rows, stats, seed=10, fraction=0.5)
        self.assertEqual(len(mixed), 4)
        self.assertEqual({row["target"] for row in mixed[:2]}, {22, 23})
        self.assertTrue(all(set(row) == {"numbers", "target"} for row in mixed))
        with self.assertRaisesRegex(ValueError, "non-training"):
            mix_replay(rows, [dict(stats[0], numbers=[10, 4, 4, 4])], 10, 0.5)

    def test_pair_bonus(self):
        numbers = [2, 3, 5, 5]
        trace = "2+3=5\n$3+2=5$. $5*5=25$. 2+2=4\n3+5=9\n4*5=20\n2-3=-1"
        self.assertEqual(verified_pairs(trace, numbers), 3)
        self.assertEqual(verified_pairs("2+3=5.1\n3+3=6\n2+3=5*6\n1+2*3=6", numbers), 0)
        rewards = efficiency_reward([1, 0.1, 0], [[9]] * 3, 9, 512, 0, pair_bonus=0.4,
                                    completions=[trace + "</think>\n3*5=15"] * 3, numbers=[numbers] * 3)
        self.assertEqual(rewards, [1.375, 0.1, 0])

    def test_validation_is_fixed_and_unseen(self):
        train, test = four_rows(make_splits(2026, 32, 8))
        rows = validation_rows(train, test)
        self.assertEqual(len(rows), 256)
        self.assertEqual(rows, validation_rows(train[::-1], test))
        all_rows = train + test + rows
        self.assertEqual(len({tuple(sorted(r["numbers"])) for r in all_rows}), len(all_rows))
        for r in rows:
            self.assertIn(r["target"], reachable(tuple(sorted(r["numbers"]))))

    def test_efficiency_only_rewards_correct_solutions(self):
        metrics = {}
        ids = [[9], [1, 1, 9], [1] * 5 + [9], [1] * 9 + [9], [9], [9]]
        rewards = efficiency_reward([1, 1, 1, 1, 0.1, 0], ids, 9, 8, 0.18, metrics.__setitem__)
        self.assertEqual(rewards, [1.18, 1.18, 1.09, 1.0, 0.1, 0])
        self.assertEqual(metrics, {"thinking_tokens": 2.5, "budget_hit_rate": 1 / 6})
        with self.assertRaises(ValueError):
            efficiency_reward([1], [[9]], 9, 8, -2)

    def test_resampling_only_uses_training_keys(self):
        rows = [dict(numbers=[4, 4, 4, 4], target=16)] * 32
        new = resample_training(rows, 5, 1.0)
        self.assertEqual(new, resample_training(rows, 5, 1.0))
        self.assertGreater(len({row["target"] for row in new}), 1)
        for row in new:
            self.assertEqual(row["numbers"], [4] * 4)
            self.assertNotEqual(row["target"], 16)
            self.assertIn(row["target"], reachable((4,) * 4))
        self.assertEqual(rows[0]["target"], 16)
        with self.assertRaises(ValueError):
            resample_training(rows, 1, 1.1)

    def test_rescore_checks_raw_answers_and_seeded_problems(self):
        cfg = OmegaConf.create({"seed": 2026, "eval_per_size": 1})
        _, (problem,) = four_rows(make_splits(cfg.seed, 1, 1))
        reply = dict(problem, solved=True, answer="wrong", raw="trace</think>wrong")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "after.jsonl"
            path.write_text(json.dumps(reply))
            self.assertEqual(rescore_four(cfg, path)["solved"], 0)
            path.write_text(json.dumps(dict(reply, answer="edited")))
            with self.assertRaisesRegex(ValueError, "raw generation"):
                rescore_four(cfg, path)
            path.write_text(json.dumps(dict(reply, target=0)))
            with self.assertRaisesRegex(ValueError, "seeded"):
                rescore_four(cfg, path)
            path.write_text("")
            with self.assertRaises(ValueError):
                rescore_four(cfg, path)

    def test_only_mask_injected_tokens(self):
        ids = torch.tensor([[2, 1, 3, 5, 6, 7], [2, 3, 4, 5, 1, 7]])
        self.assertEqual(policy_mask(ids, budget=3, end=1, closing_length=2).tolist(), [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0, 1],
        ])
        self.assertTrue(policy_mask(ids, budget=8, end=1, closing_length=2).all())
        self.assertEqual(policy_mask(ids, 3, 1, 2, answer_tokens=2).tolist(), [
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0, 1],
        ])

    def test_filter_training_only(self):
        keep = {"numbers": [1, 2, 3, 20], "target": 26}
        held = {"numbers": [5, 5, 5, 1], "target": 16}
        problems = {
            "train": [keep, {"numbers": [2, 3, 4]}, {"numbers": [1, 3, 21, 4]}],
            "test": [held, {"numbers": [1, 2, 3]}],
        }
        self.assertEqual(four_rows(problems), ([keep], [held]))
        problems["train"].append({"numbers": [5, 1, 5, 5], "target": 14})
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            four_rows(problems)
