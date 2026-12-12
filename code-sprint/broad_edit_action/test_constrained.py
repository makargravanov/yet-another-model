"""Small invariant checks for inference-time candidate enumeration."""
import unittest

import torch

from broad_edit_action.constrained import candidates, repeat_batch


class ConstrainedTests(unittest.TestCase):
    def test_only_unique_atomic_locations(self):
        source = "def solve(items):\n    if len(items) >= 1:\n        return 2\n    return 2\n"
        actions = candidates(source + "\n# Change whatever makes sense.")
        self.assertIn("PATCH >= TO >\n", actions)
        self.assertIn("PATCH 1 TO 2\n", actions)
        self.assertNotIn("PATCH 2 TO 3\n", actions)
        self.assertEqual(actions, candidates(source + "\n# No different source."))

    def test_negative_literal_is_not_an_allowed_integer_site(self):
        self.assertEqual(candidates("def solve():\n    return -1\n\n# test"), [])

    def test_nested_cache_expands_only_batch(self):
        x = torch.arange(16).reshape(1, 4, 4)
        tuple_cache = ([x], x)
        y = repeat_batch(tuple_cache, 3)
        self.assertEqual(tuple(y[0][0].shape), (3, 4, 4))
        self.assertTrue(torch.equal(y[1][2], x[0]))
        with self.assertRaises(ValueError):
            repeat_batch(y, 3)


if __name__ == "__main__":
    unittest.main()
