import unittest
from collections import Counter
from fractions import Fraction

from picoformer.resistor_pipeline import kind, networks, question, validation
from picoformer.resistors import evaluate_expression, minimum_size, needs_mixed_connections


class PipelineTest(unittest.TestCase):
    def test_weighted_policy(self):
        import torch
        from picoformer.countdown_grpo import policy_mask
        ids = torch.tensor([[1, 2, 3, 4, 9, 4, 8], [1, 9, 4, 8, 0, 0, 0]])
        weights = policy_mask(ids, 3, 9, 3, answer_tokens=2, thinking_weight=0.25)
        self.assertEqual(weights.tolist(), [[.25, .25, .25, 0, 0, 0, 1], [.25, 1, 1, 1, 0, 0, 0]])

    def test_strata(self):
        rows, pool = validation()
        self.assertEqual(len({tuple(r["available"]) for r in rows}), 320)
        self.assertFalse(set(pool).intersection(tuple(r["available"]) for r in rows))
        counts = Counter((r["minimum"], r["topology"]) for r in rows)
        for n in range(2, 5):
            self.assertEqual(counts[n, "series"], 32)
            self.assertEqual(counts[n, "parallel"], 32)
            self.assertEqual(counts[n, "mixed"], 64 if n > 2 else 0)
        for r in rows:
            self.assertEqual(r["topology"] == "mixed", needs_mixed_connections(r))
            self.assertEqual(minimum_size(r["available"], Fraction(r["target"]), 5), r["minimum"])

    def test_minimal_witnesses(self):
        for values in ((100, 150, 1000), (100, 220, 330), (150, 1500, 15000)):
            seen = set()
            for row in networks(values):
                target = Fraction(row["target"])
                n = row["minimum"]
                self.assertNotIn(target, seen)
                seen.add(target)
                self.assertEqual(evaluate_expression(row["solution"], values), (target, n))
                self.assertEqual(minimum_size(values, target, n), n)
                self.assertEqual(kind(values, target, n), row["topology"])
                self.assertEqual(question(row), question(dict(available=values, target=str(target))))

    def test_five_resistor_extension(self):
        old, _ = validation()
        rows, pool = validation(5)
        self.assertEqual({tuple(r["available"]) for r in old},
                         {tuple(r["available"]) for r in rows if r["minimum"] <= 4})
        self.assertEqual(len({tuple(r["available"]) for r in rows}), 448)
        self.assertTrue(set(pool).isdisjoint(tuple(r["available"]) for r in rows))
        five = [r for r in rows if r["minimum"] == 5]
        self.assertEqual(Counter(r["topology"] for r in five),dict(series=32,parallel=32,mixed=64))
        for r in five:
            target = Fraction(r["target"])
            self.assertEqual(minimum_size(r["available"],target,5),5)
            self.assertEqual(kind(r["available"],target,5),r["topology"])
        values = (100, 220, 100000)
        five_train = [r for r in networks(values, 5) if r["minimum"] == 5]
        self.assertTrue(five_train)
        for r in five_train:
            self.assertEqual(evaluate_expression(r["solution"],values),(Fraction(r["target"]),5))


if __name__ == "__main__":
    unittest.main()
