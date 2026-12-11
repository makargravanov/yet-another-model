"""Synthetic fixtures only: no source downloads or execution in these tests."""
import ast
import unittest

from .natural import extract, extract_examples
from .natural_exclude import body_hash, prompt_hash


SOURCE = '''def twice(value: int) -> int:
    """Return double the supplied integer.

    >>> twice(3)
    6
    >>> twice(-2)
    -4
    """
    return value * 2
'''


def sample(source=SOURCE, exclude=None):
    if exclude is None:
        exclude = (set(), set())
    return extract(ast.parse(source).body[0], "maths/example.py", exclude, (set(), set()))


class NaturalTests(unittest.TestCase):
    def test_extract_and_check(self):
        row, reason = sample()
        self.assertEqual(reason, "included")
        self.assertEqual(row["split"], "train")
        self.assertEqual(row["check_status"], "pass")
        self.assertEqual(row["literal_examples"], 2)
        self.assertNotIn(">>>", row["prompt"] + row["code"])
        self.assertIn("def solve(value):", row["code"])

    def test_no_indirect_calls_or_unsupported_inputs(self):
        doc = ">>> twice(len([1]))\n2\n>>> twice('a' + 'b')\n'abab'\n>>> other(3)\n6"
        self.assertEqual(extract_examples(doc, "twice"), [])
        self.assertEqual(sample(SOURCE.replace("value * 2", "helper(value)"))[1],
                         "unsupported_dependencies")

    def test_do_not_strip_raises(self):
        guarded = SOURCE.replace("    return value * 2",
                                 '    if value == 0:\n        raise ValueError("zero")\n    return value * 2')
        row, _ = sample(guarded)
        self.assertIn("raise ValueError", row["code"])
        self.assertEqual(row["check_status"], "unsupported")
        self.assertEqual(row["cases"], [])

    def test_incorrect_reference_excluded(self):
        _, status = sample(SOURCE.replace("value * 2", "value * 3"))
        self.assertEqual(status, "failing_examples")

    def test_one_way_code_and_prompt_hashes(self):
        candidate = ast.parse("def other(n):\n return n*2").body[0]
        canon = {body_hash(candidate)}
        self.assertEqual(sample(exclude=(set(), canon))[1], "holdout_fingerprint")
        blocked = {prompt_hash("RETURN DOUBLE the supplied integer!")}
        self.assertEqual(sample(exclude=(blocked, set()))[1], "holdout_fingerprint")


if __name__ == "__main__":
    unittest.main()
