import unittest

from picoformer.resistor_direct import audit, decide
from picoformer.resistor_student import encode_direct, learning_rate


class DirectSFTTest(unittest.TestCase):
    def test_stopping(self):
        scores = {0: 20, 100: 25, 500: 40, 1000: 70, 2000: 100, 4000: 150}
        scores.update({step: 155 for step in range(6000, 16000, 2000)})
        self.assertIsNone(decide(scores))
        scores[16000] = 154
        result = decide(scores)
        self.assertEqual(result["step"], 6000)
        self.assertEqual(result["anchor"], 4000)
        self.assertEqual(result["stopped_at"], 16000)
        scores[16000] = 156
        self.assertIsNone(decide(scores))
        self.assertAlmostEqual(learning_rate(1,80000),1e-5)
        self.assertAlmostEqual(learning_rate(80000,80000),5e-6)

    def test_permuted_leakage(self):
        a = dict(available=[100, 150, 1000], target="250")
        b = dict(available=[150, 1000, 100], target="1250")
        for splits in (([a], [b], []), ([a], [], [b]), ([], [a], [b])):
            with self.assertRaisesRegex(ValueError, "Shared value sets"):
                audit(*splits)

    def test_only_exact_solution_and_eos_are_labels(self):
        class Tokenizer:
            eos_token_id = 1

            def apply_chat_template(self, messages, *, enable_thinking, **kwargs):
                if enable_thinking:
                    raise AssertionError("Thinking enabled")
                return messages[0]["content"] + "\n"

            def encode(self, text, **kwargs):
                return list(map(ord,text))

        solution = "series(100,150)"
        x, start, labels, size = encode_direct(Tokenizer(),dict(prompt="question",solution=solution))
        self.assertEqual(labels,list(map(ord,solution))+[1])
        self.assertEqual(len(x)-start,size)
        self.assertEqual(x[start+1:],labels[:-1])
