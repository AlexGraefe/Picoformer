import unittest
from unittest.mock import patch

from picoformer.countdown_evaluate import example_indices, thinking_examples


class CountdownEvaluationTest(unittest.TestCase):
    def test_stratified_selection(self):
        rows = [{"numbers": [1] * size} for size in (3, 4) for _ in range(256)]
        selected = example_indices(rows)
        self.assertEqual(selected, example_indices(rows))
        self.assertEqual(len(set(selected)), 10)
        self.assertEqual(sum(i < 256 for i in selected), 5)

    def test_thinking_limit_only_closes_unfinished_traces(self):
        import torch
        from transformers import BatchEncoding, LogitsProcessorList

        class Tokenizer:
            eos_token_id = 0

            def apply_chat_template(inner, *args, **kwargs):
                self.assertTrue(kwargs["enable_thinking"])
                return "prompt"

            def __call__(inner, *args, **kwargs):
                return BatchEncoding({"input_ids": torch.tensor([[2], [2]])})

            def convert_tokens_to_ids(inner, token):
                self.assertEqual(token, "</think>")
                return 1

            def encode(inner, text, **kwargs):
                return [1]

            def decode(inner, tokens):
                return "".join(["", "</think>", "x", "1+2+3"][i] for i in tokens)

        class Model:
            device = "cpu"

            def generate(inner, input_ids, logits_processor, **kwargs):
                prefix = torch.tensor([[2, 2, 2], [2, 2, 1]])
                scores = torch.zeros(2, 4)
                scores[:, 3] = 1
                processor = LogitsProcessorList(logits_processor)
                self.assertEqual(processor(input_ids, scores).argmax(-1).tolist(), [3, 3])
                self.assertEqual(processor(prefix, scores).argmax(-1).tolist(), [1, 3])
                return torch.tensor([[2, 2, 2, 1, 3, 0], [2, 2, 1, 3, 0, 0]])

        with patch("picoformer.countdown_evaluate.THINK_LIMIT", 2):
            rows = [{"numbers": [1, 2, 3], "target": 6}] * 2
            forced, natural = thinking_examples(Model(), Tokenizer(), rows)
        self.assertTrue(forced["forced_close"])
        self.assertFalse(natural["forced_close"])
        self.assertEqual(forced["trace"], "xx")
        self.assertEqual(natural["trace"], "x")
        for reply in (forced, natural):
            self.assertTrue(reply["solved"])
            self.assertEqual(reply["answer"], "1+2+3")
            self.assertTrue(reply["finished"])
