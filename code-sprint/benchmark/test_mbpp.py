"""Fixture tests, plus a local-only integrity check of frozen MBPP rows if present."""
import hashlib
import json
import unittest

from .evaluate import individual, read_jsonl
from .mbpp import CACHE, PARTITIONS, assertion, extract, prior_hashes, raw_hashes
from .natural_exclude import prompt_hash


def fixture(**changes):
    record = dict(task_id=782, text="Increase an integer by two.",
                  code='def more(x):\n    """Add two."""\n    return x + 2\n',
                  test_setup_code="", challenge_test_list=[],
                  test_list=["assert more(-2) == 0", "assert 2 == more(0)", "assert more(10) == 12"])
    return {**record, **changes}


def blank():
    return set(), set()


def attempt(**changes):
    return extract(fixture(**changes), "train", blank(), blank())


class StaticFilter(unittest.TestCase):
    def test_exact_literals(self):
        self.assertEqual(assertion("assert f([-1, 1], 'z') == [0, None]", "f"),
                         {"args": [[-1, 1], "z"], "expected": [0, None]})
        self.assertIs(assertion("assert True is f(3)", "f")["expected"], True)
        self.assertIs(assertion("assert f(3)", "f")["expected"], True)
        self.assertIs(assertion("assert not f(3)", "f")["expected"], False)
        for text in ("assert f(3) == sum([1, 2])", "assert g(3) == 3",
                     "assert f(x=3) == 3", "assert f(1) == 1 == 1", "assert f(1) is 1",
                     "assert f(0) == (0,)", "assert f(0) == 0; assert f(1) == 1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                assertion(text, "f")

    def test_only_complete_and_distinct(self):
        data, reason = attempt()
        self.assertEqual(reason, "included")
        self.assertEqual(data["code"], "def solve(x):\n    return x + 2")
        self.assertEqual(data["id"], "mbpp/782")
        self.assertNotIn("assert", data["prompt"])
        cases = fixture()["test_list"]
        self.assertEqual(attempt(test_list=cases[:2])[1], "test_count")
        self.assertEqual(attempt(test_list=cases[:2] + [cases[0]])[1], "duplicate_inputs")
        self.assertEqual(attempt(test_list=cases[:2] + ["assert more(1) == 2"])[1],
                         "reference_wrong")
        self.assertEqual(attempt(test_setup_code="a = 1")[1], "test_setup")

    def test_partitions_and_standalone(self):
        for other in (0, 1, 510, 511, 600, 975):
            with self.subTest(other=other), self.assertRaises(ValueError):
                attempt(task_id=other)
        self.assertEqual(attempt(code="def more(x): return more(x)")[1], "name_dependency")
        self.assertEqual(attempt(code="import math\ndef more(x): return x + 2")[1],
                         "nonstandalone")
        self.assertEqual(attempt(code="def more(x): return other(x)")[1],
                         "reference_unsupported")

    def test_train_blocking(self):
        row = fixture()
        hashes = raw_hashes(fixture(code="def other(n): return n + 2", text="Other."))
        for blocked in (hashes, ({prompt_hash(row["text"])}, set())):
            self.assertEqual(extract(row, "train", blocked, blank())[1],
                             "prior_or_cross_partition_overlap")
        seen = blank()
        self.assertEqual(extract(row, "train", blank(), seen)[1], "included")
        self.assertEqual(extract(row, "train", blank(), seen)[1], "within_partition_duplicate")


# Python 3.12 reference rendering (ast.unparse). Never contact the network from a test.
PINS = {
    "train": (64, "5ac7445a2f2dbb58866fc4fb558b5bf6ba530065b7525ccca833e5ebff48de1c"),
    "val": (16, "8b50923854874caa033af8719807ff623c2e0f908010f89611f104356f9acb04"),
    "test": (113, "a6b356fa2df07164b8d18ef5bd1184e4b6eddf4bf3eb94fedaea8ad8a0618b0d"),
}


@unittest.skipUnless((CACHE / "manifest.json").is_file(), "No local MBPP cache")
class FrozenSlice(unittest.TestCase):
    def test_integrity(self):
        src = CACHE / "source" / "mbpp.jsonl"
        index = {x["task_id"]: x for x in map(json.loads, src.read_text().splitlines())}
        prompts, bodies, _ = prior_hashes(CACHE, offline=True)
        for split, ids in PARTITIONS.items():
            if split != "prompt":
                path = CACHE / (split + ".jsonl")
                expected_n, digest = PINS[split]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                records = read_jsonl(path)
                self.assertEqual(len(records), expected_n)
                scores = list(individual(records, records))
                self.assertTrue(all(s["passed"] and s["n_passed"] == 3 for s in scores))
                for record in records.values():
                    tid = record["task_id"]
                    self.assertIn(tid, ids)
                    self.assertEqual(record["split"], split)
                    t, c = raw_hashes(index[tid])
                    self.assertEqual(len(c), 1)
                    self.assertTrue(prompts.isdisjoint(t))
                    self.assertTrue(bodies.isdisjoint(c))
                    prompts.update(t)
                    bodies.update(c)
            for tid in ids:
                t, c = raw_hashes(index[tid])
                prompts.update(t)
                bodies.update(c)


if __name__ == "__main__":
    unittest.main()
