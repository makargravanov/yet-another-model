from collections import Counter
import unittest

from mixed_data import ALPHABET
from span_probe_data import LABELS, evaluate, sample


class ProbeTest(unittest.TestCase):
    def test_swaps_keep_queries_and_only_reorder_items(self):
        for label in LABELS:
            rows = list(sample(label, stories=10))
            self.assertEqual(len(rows), 40)
            for i in range(0, len(rows), 4):
                first, second, swapped_first, swapped_second = rows[i:i+4]
                self.assertEqual((first[1], second[1]), (swapped_second[1], swapped_first[1]))
                self.assertEqual(Counter(first[0]), Counter(swapped_first[0]))
                self.assertEqual(Counter(second[0]), Counter(swapped_second[0]))
                self.assertTrue(set(first[0]) <= set(ALPHABET))
                self.assertNotEqual(first[0], swapped_first[0])

    def test_constant_guess_fails_all_four_metric(self):
        rows = evaluate(lambda ps: (["рис"]*len(ps), [True]*len(ps)), ALPHABET, stories=10)
        self.assertEqual(set(rows), set(LABELS))
        self.assertTrue(all(row["all_four_correct"] == 0 for row in rows.values()))


if __name__ == "__main__":
    unittest.main()
