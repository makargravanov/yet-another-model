"""Matched validation wording: no test examples or model predictions involved."""
import unittest
from collections import Counter

from .generate import generate
from .wording import derive, describe, VARIANTS


class WordingTests(unittest.TestCase):
    def setUp(self):
        data = generate(train_per_family=256, held_per_group=4)
        self.train = {r["id"]: r for r in data["train"]}
        self.val = {r["id"]: r for r in data["val"]}

    def test_matched_variants(self):
        data, vocab = derive(self.train, self.val, 415)
        self.assertEqual(len(data["original"]), 8)
        for variant in VARIANTS:
            for src, row in zip(data["original"], data[variant]):
                for key in ("id", "cases", "code", "family", "challenge", "split"):
                    self.assertEqual(row[key], src[key])
            if variant != "original":
                self.assertEqual(describe(data[variant], vocab)["unknown_occurrences"], 0)
        for familiar, order, connectors in zip(data["familiar"], data["order"], data["connectors"]):
            lexical = vocab.encode(familiar["prompt"])
            self.assertEqual(Counter(lexical), Counter(vocab.encode(order["prompt"])))
            self.assertEqual(len(lexical), len(vocab.encode(connectors["prompt"])))

    def test_rejects_non_val_rows(self):
        bad = {k: dict(v, split="test") for k, v in self.val.items()}
        with self.assertRaises(ValueError):
            derive(self.train, bad, 415)


if __name__ == "__main__":
    unittest.main()
