"""Fixture checks for the broad-128 exclusions; no generated-model calls."""
import unittest

from broad_mix.prepare import group_key
from .guard import prepare
from .natural_exclude import prompt_hash
from .oci import signatures
from .oci_extend import EXT, Holdout, PINS
from .oci_extend_audit import verify


def record(uid, code, prose):
    return dict(id=uid, code=code, prompt=f"Implement a function.\n{prose}",
                source_prompt_sha256=prompt_hash(str(uid)),
                internal_group=group_key(code), group_sha256=signatures(prepare(code))[1],
                split="val")


class ExtensionFilters(unittest.TestCase):
    def setUp(self):
        self.ref = record("old", "def solve(x): return x + 7", "Add seven.")
        self.held = Holdout([self.ref])

    def test_exact_fine_and_coarse_are_different(self):
        same = record("a", "def solve(value): return value + 7", "Increase by seven.")
        different_number = record("b", "def solve(value): return value + 12", "Add twelve.")
        different_operation = record("c", "def solve(value): return value - 1", "Subtract one.")
        self.assertEqual(self.held.collisions(same), ["body", "fine", "coarse"])
        self.assertEqual(self.held.collisions(different_number), ["fine", "coarse"])
        self.assertEqual(self.held.collisions(different_operation), ["coarse"])

    def test_prompt_id_and_source(self):
        clean = record("other", "def solve(x): return abs(x)", "Absolute value.")
        self.assertEqual(self.held.collisions(clean), [])
        changed = dict(clean, prompt="Changed header.\nADD SEVEN!")
        self.assertEqual(self.held.collisions(changed), ["text"])
        by_source = dict(clean, source_prompt_sha256=self.ref["source_prompt_sha256"])
        self.assertEqual(self.held.collisions(by_source), ["text"])
        self.assertEqual(self.held.collisions(dict(clean, id="old")), ["id"])

    def test_limits_and_malformed_roles(self):
        self.assertEqual(list(PINS), list(range(3, 11)))
        self.assertEqual(sum(pair[0] for pair in PINS.values()), 968895214)
        with self.assertRaises(ValueError):
            Holdout([dict(self.ref, split="train")])
        with self.assertRaises(ValueError):
            Holdout([dict(self.ref, internal_group="bad")])

    @unittest.skipUnless((EXT / "READY").is_file(), "No sealed expansion locally")
    def test_frozen_expansion(self):
        audit = verify()
        self.assertEqual((EXT / "READY").read_text(),
                         f"{audit['n']} {audit['sha256']}\n")


if __name__ == "__main__":
    unittest.main()
