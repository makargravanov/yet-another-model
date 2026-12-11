"""Synthetic tests for the static Exercism loader, with no network or upstream code."""
import ast
import unittest

from .exercism import assertions, candidate, paths
from .natural_exclude import body_hash

EXAMPLE = '''def combine(a, b):
    """Add the two arguments."""
    return a + b
'''
CHECKS = [
    dict(args=[0, 0], expected=0),
    dict(args=[5, -2], expected=3),
    dict(args=[10, 4], expected=14),
]


def attempt(cases, body_holdouts=None):
    return candidate("fake/path/fixture/example.py", ast.parse(EXAMPLE).body[0],
                     "Add the two arguments.", cases, {"authored": len(cases)},
                     (set(), body_holdouts or set()), (set(), set()))


class StaticChecks(unittest.TestCase):
    def test_extract_only_named_direct_literal_calls(self):
        tests = "self.assertEqual(add(0, -2), -2)\nself.assertIs(other(3), True)"
        self.assertEqual(assertions(tests, "add"), [{"args": [0, -2], "expected": -2}])
        with self.assertRaises(ValueError):
            assertions("self.assertEqual(add(2, 1), sum([1, 2]))", "add")

    def test_require_all_checks(self):
        row, status = attempt(CHECKS)
        self.assertEqual(status, "included")
        self.assertEqual(row["split"], "train")
        self.assertEqual(row["code"], "def solve(a, b):\n    return a + b")
        self.assertEqual(attempt(CHECKS + [dict(args=[1, 1], expected=1)])[1], "wrong")
        self.assertEqual(attempt(CHECKS[:2])[1], "insufficient_cases")

    def test_fingerprint_exclusion(self):
        other = ast.parse("def other(x, y): return x + y").body[0]
        self.assertEqual(attempt(CHECKS, {body_hash(other)})[1], "holdout_fingerprint")

    def test_small_source_allowlist(self):
        sources = list(paths())
        self.assertEqual(len(set(sources)), 19)
        self.assertEqual(sum(p.startswith("LICENSE") for p in sources), 2)


if __name__ == "__main__":
    unittest.main()
