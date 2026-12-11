import unittest
from collections import Counter
import torch
from corpus import Vocabulary
from memory_diagnostic import matched_stories, score_choices
from models import build, predict


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_matched_word_orders_hold_bags_and_lengths_constant(self):
        for (_, a, keys, x, y), (_, b, _, _, _) in zip(
            matched_stories()[::2], matched_stories()[1::2]
        ):
            for key in a:
                self.assertEqual(len(a[key]), len(b[key]))
                self.assertEqual(Counter(a[key]), Counter(b[key]))
            self.assertEqual(Counter(a[False, keys[0]]), Counter(a[True, keys[0]]))
            self.assertNotEqual(x, y)

    def test_vectorized_answer_score_equals_incremental_chain(self):
        vocab = Vocabulary(["ab=1; a?", "12"])
        rows = [("a?", "12"), ("ab=1; a?", "2")]
        model = build("graph", len(vocab.chars)).eval()
        measured = score_choices(model, "graph", vocab, rows)
        with torch.no_grad():
            for (p, answer), score in zip(rows, measured):
                expected = 0.0
                for c in answer + "\0":
                    prefix = vocab.encode(p).unsqueeze(0)
                    expected += float(predict(model, "graph", prefix)[0, -1].log_softmax(-1)[vocab.ids[c]])
                    p += c
                self.assertAlmostEqual(expected, score, places=5)


if __name__ == "__main__":
    unittest.main()
