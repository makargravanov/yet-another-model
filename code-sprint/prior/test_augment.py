import ast
import random
import re
import unittest

from prior.augment import augment, candidates, draw_literal, replace


class AugmentTests(unittest.TestCase):
    def test_only_unique_positive_scalar(self):
        self.assertEqual(candidates("add 8", "x = x + 8"), ["8"])
        self.assertEqual(candidates("add 8", "x = x + 8 + 8"), [])
        self.assertEqual(candidates("add 8 then 8", "x = x + 8"), [])
        self.assertEqual(candidates("take the last 2", "x = x[-2:]"), [])
        self.assertEqual(candidates("keep 2 elements", "x = x[:2]"), [])
        self.assertEqual(candidates("add 2", "x = x + -2"), [])
        self.assertEqual(candidates("add 2.5", "x = x + 2.5"), [])
        self.assertEqual(candidates("subtract 3", "x = 3 - x"), ["3"])
        self.assertEqual(candidates("cap at 5", "x = min(x, 5)"), ["5"])
        self.assertEqual(candidates("above 7", "x = [v for v in x if v > 7]"), ["7"])

    def test_complete_integer_token(self):
        self.assertEqual(replace("x2, 22 or 2.1 or 2.", "2", "340"), "x2, 22 or 2.1 or 340.")

    def test_change_in_lockstep(self):
        rows = [dict(prompt=f"add {n}", code=f"x = x + {n}", split="train",
                     family="integer", cases=[{}]) for n in range(1, 9)]
        changed, stats = augment(rows)
        self.assertEqual(stats["changed"], 2)
        self.assertEqual(augment(rows)[0], changed)
        for row in changed:
            n = row["prompt"].split()[-1]
            self.assertEqual(row["code"], "x = x + " + n)
            self.assertNotIn("cases", row)
            ast.parse(row["code"])
        with self.assertRaises(ValueError):
            augment([dict(rows[0], split="val")])

    def test_alternate_support(self):
        rng = random.Random(901)
        for _ in range(1000):
            s = draw_literal(rng)
            self.assertTrue(200 <= int(s) <= 899)
            self.assertIsNone(re.search(r"1\d", s))


if __name__ == "__main__":
    unittest.main()
