import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from picoformer import resistor_student
from picoformer.resistor_distill import extra_problems, key, problems, topology, write
from picoformer.resistor_student import collect, encode
from picoformer.resistors import needs_mixed_connections, prediction


class DistillationTest(unittest.TestCase):
    def test_expanded_training_requires_complete_replies(self):
        train, test = problems()
        extra = extra_problems(train, test)[:2]

        def incorrect(row):
            return dict(prediction(row, "invalid"), raw="trace</think>invalid", trace_tokens=1)

        with tempfile.TemporaryDirectory() as d, patch.object(resistor_student, "OUT", Path(d)), \
                patch.object(resistor_student, "extra_problems", return_value=extra):
            write(Path(d) / "teacher.jsonl", map(incorrect, train))
            write(Path(d) / "teacher-test.jsonl", map(incorrect, test[128:]))
            write(Path(d) / "train-extra.jsonl", extra)
            write(Path(d) / "teacher-extra.jsonl", [incorrect(extra[0])])
            with self.assertRaisesRegex(ValueError, "Incomplete dataset"):
                resistor_student.training_data(True)
            write(Path(d) / "teacher-extra.jsonl", map(incorrect, extra))
            candidates, selected, heldout = resistor_student.training_data(True)
            self.assertEqual(len(candidates), 1130)
            self.assertEqual([key(r) for r in candidates if not r["moved"]],
                             [key(r) for r in train + extra])
            self.assertEqual(heldout, test[:128])
            self.assertEqual(selected, [])

    def test_extra_split(self):
        train, test = problems()
        extra = extra_problems(train, test)
        self.assertEqual(len(extra), 3000)
        self.assertEqual(len({key(r) for r in train + test + extra}), 4256)
        self.assertTrue({tuple(r["available"]) for r in test}.isdisjoint(
            tuple(r["available"]) for r in extra))
        self.assertEqual(Counter((r["minimum"], "/" in r["target"]) for r in extra),
                         {(n, fraction): 375 for n in range(2, 6) for fraction in (True, False)})

    def test_pilot_split(self):
        train, evaluation = problems()
        self.assertEqual(len(train), 1000)
        self.assertEqual(len(evaluation), 256)
        self.assertEqual(len({key(r) for r in train + evaluation}), 1256)
        pilot = train + evaluation[128:]
        heldout = evaluation[:128]
        self.assertTrue({tuple(r["available"]) for r in heldout}.isdisjoint(
            tuple(r["available"]) for r in pilot))
        self.assertEqual(Counter(r["topology"] for r in heldout), dict(mixed=55, series=37, parallel=36))
        self.assertEqual(Counter(r["minimum"] for r in heldout), {n: 32 for n in range(2, 6)})
        for r in pilot + heldout:
            self.assertEqual(topology(r) == "mixed", needs_mixed_connections(r))

    def test_saved_predictions_checked(self):
        row = dict(available=[100, 150, 220], target="200", minimum=2)
        reply = dict(prediction(row, "series(100,100)"), trace_tokens=4095)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "answers.jsonl"
            write(path, [reply])
            self.assertEqual(collect([row], [path]), [reply])
            for invalid in [[], [reply, reply], [dict(reply, optimal=False)],
                            [dict(reply, trace_tokens=4097)], [dict(reply, target="300")]]:
                write(path, invalid)
                with self.assertRaises(ValueError):
                    collect([row], [path])

    def test_shifted_teacher_labels(self):
        class Tokenizer:
            eos_token_id = 1

            def apply_chat_template(self, *args, **kwargs):
                return "prompt"

            def encode(self, text, **kwargs):
                return [2] if text == "</think>" else list(map(ord, text))

        row = dict(answer="100", raw="abc</think>100", finished=True, forced_close=True)
        tokens, start, labels, final = encode(Tokenizer(), dict(prompt="task", teacher=row))
        self.assertEqual(len(tokens)-start, len(labels))
        self.assertEqual(tokens[start+1:start+4], labels[:3])
        self.assertEqual(labels[3], -100)
        self.assertEqual(labels[-final:], [49, 48, 48, 1])
