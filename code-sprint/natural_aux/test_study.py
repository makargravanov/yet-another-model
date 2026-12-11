"""Data construction invariants; no model training."""
from collections import Counter
import random
import unittest

from .prepare import group_key, split, replace, TRAIN_SEED, DOSE


class AuxiliaryStudy(unittest.TestCase):
    def test_group_disjoint_and_row_order_independent(self):
        rows = [dict(id=f"{data}-{source}-{i}", dataset=data, split="train",
                     source=f"exercises/concept/ex{source}/.meta/example.py" if data == "exercism"
                     else f"maths/example{source}.py")
                for data in ("natural", "exercism") for source in range(6) for i in range(2)]
        train, val = split(rows)
        self.assertEqual(len(val), 10)
        self.assertFalse({group_key(r) for r in train} & {group_key(r) for r in val})
        reversed_train, _ = split(list(reversed(rows)))
        self.assertEqual({r["id"] for r in reversed_train}, {r["id"] for r in train})
        self.assertTrue(all(r["split"] == "val" for r in val))

    def test_replacements_scattered_across_epoch(self):
        base = [dict(id=str(i), suite="synthetic") for i in range(12746)]
        aux = [dict(id=f"a{i}", suite="natural") for i in range(25)]
        mixed, locations = replace(base, aux)
        self.assertEqual(len(locations), round(DOSE * len(base)))
        self.assertEqual(len({r["id"] for r in mixed}), len(base))
        actual = {i for i, (a, b) in enumerate(zip(base, mixed)) if a != b}
        self.assertEqual(actual, set(locations))
        counts = Counter(mixed[i]["original_id"] for i in locations)
        self.assertEqual(Counter(counts.values()), {10: 20, 11: 5})
        order = list(range(len(base)))
        random.Random(TRAIN_SEED).shuffle(order)
        histogram = Counter(i * 5 // len(base) for i, row in enumerate(order) if row in actual)
        self.assertEqual(len(histogram), 5)
        self.assertLess(max(histogram.values()), 90)


if __name__ == "__main__":
    unittest.main()
