"""Local fixtures only; never fetch or run imported task code."""
import ast
import json
import unittest

from .oci import control_flow, extract, probes, signatures
from .oci_audit import verify
from .oci_source import CACHE


def empty():
    return set(), set(), set()


def row(*, function="return [x + 2 for x in values]", question="Add two to each item.",
        spec="Return integers increased by two.", uid="a" * 32):
    code = f'def adjust(values):\n    """{spec}"""\n    {function}'
    tests = ["assert adjust([4, 1]) == [6, 3]", "assert adjust([]) == []",
             "assert adjust([-3]) == [-1]"]
    return (3, uid, question, f"```python\n{code}\n```", json.dumps(tests),
            json.dumps(["pass"] * 3))


class SourceSelection(unittest.TestCase):
    def test_check_all_assertions(self):
        item, status = extract(row(), empty(), empty())
        self.assertEqual(status, "included")
        self.assertEqual(item["split"], "train")
        self.assertEqual(item["control_flow"], "comprehension")
        self.assertEqual(item["code"], "def solve(values):\n    return [x + 2 for x in values]")
        self.assertNotIn("assert", item["prompt"])
        wrong = row(function="return values")
        self.assertEqual(extract(wrong, empty(), empty())[1], "guard_wrong")
        extra = row(function="return values\n\ndef second(x): return x")
        self.assertEqual(extract(extra, empty(), empty())[1], "extra_code")

    def test_provenance_and_nonliteral_checks(self):
        first = row()
        with self.assertRaises(ValueError):
            probes("adjust", first[4], '["pass","pass","fail"]')
        with self.assertRaises(ValueError):
            probes("adjust", json.dumps(["assert adjust([1]) == [3]"] * 3), first[5])
        with self.assertRaises(ValueError):
            probes("adjust", first[4].replace("[6, 3]", "another_call()"), first[5])
        self.assertEqual(extract(row(question="Read files."), empty(), empty())[1], "scope")

    def test_grouping(self):
        a = ast.parse("def alpha(x): return x + 3").body[0]
        b = ast.parse("def beta(n): return n + 4").body[0]
        c = ast.parse("def gamma(y): return y - 3").body[0]
        self.assertEqual(signatures(a), signatures(b))
        self.assertNotEqual(signatures(a)[0], signatures(c)[0])
        self.assertEqual(signatures(a)[1], signatures(c)[1])
        self.assertEqual(control_flow(a), "straight")
        seen = empty()
        item, _ = extract(row(), empty(), seen)
        self.assertEqual(extract(row(), empty(), seen)[1], "duplicate")
        blocked = empty()
        blocked[2].add(item["body_shape_sha256"])
        self.assertEqual(extract(row(), blocked, empty())[1], "previous_sources")

    @unittest.skipUnless((CACHE / "READY").exists(), "No frozen OpenCodeInstruct cache")
    def test_checked_corpus(self):
        result = verify(CACHE)
        self.assertEqual((CACHE / "READY").read_text(),
                         f"{result['n']} {result['sha256']}\n")


if __name__ == "__main__":
    unittest.main()
