import unittest

from broad_mix.prepare import group_key


class GroupKey(unittest.TestCase):
    def test_invariance_to_formatting_alpha_literals(self):
        same=["def solve(x):\n y=x+1\n return y",
              "def solve(q):\n  \"\"\"Help.\"\"\"\n  z=q+7\n  return z"]
        self.assertEqual(*map(group_key,same))
        self.assertNotEqual(group_key(same[0]),group_key(same[0].replace("+","-")))
        self.assertNotEqual(group_key(same[0]),group_key(same[0].replace("return y","return x")))

    def test_standalone_only(self):
        with self.assertRaises(ValueError):
            group_key("x = 3\ndef solve(x): return x")
