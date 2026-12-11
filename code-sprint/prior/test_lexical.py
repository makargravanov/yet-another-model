"""Run from the lab root with python -m unittest prior.test_lexical."""
from copy import deepcopy
import random
import unittest

import torch

from architecture.lex import Vocabulary
from prior.lexical import associations, initialize


class LexicalTests(unittest.TestCase):
    def setUp(self):
        # The same nuisance word occurs equally often with either label.
        self.train = [
            {"prompt": f"solve x {word} {adverb}", "code": f"x {symbol} 7", "split": "train"}
            for word, symbol in [("Add", "+"), ("add", "+"), ("halve", "/"), ("Halve", "/")]
            for adverb in ("now", "again")
            for _ in range(10)
        ]
        self.vocab = Vocabulary.fit(t for r in self.train for t in (r["prompt"], r["code"]))
        embedding = torch.nn.Embedding(len(self.vocab.tokens), 32)
        with torch.no_grad():
            embedding.weight.normal_(generator=torch.Generator().manual_seed(7))
        self.embedding = embedding

    def test_selective(self):
        xs, ys, w = associations(self.vocab, self.train)
        links = {
            self.vocab.tokens[i]: self.vocab.tokens[ys[int(row.argmax())]]
            for i, row in zip(xs, w)
        }
        self.assertEqual(links, {"Add": "+", "add": "+", "halve": "/", "Halve": "/"})
        before = self.embedding.weight.clone()
        stats = initialize(self.embedding, self.vocab, self.train)
        self.assertEqual(stats["changed"], 4)
        after = self.embedding.weight
        changed = torch.where((before != after).any(-1))[0].tolist()
        self.assertEqual(changed, xs)
        torch.testing.assert_close(before.norm(dim=-1), after.norm(dim=-1))

    def test_shuffled_is_matched_and_preserves_rng(self):
        a, b = deepcopy(self.embedding), deepcopy(self.embedding)
        py_rng, torch_rng = random.getstate(), torch.get_rng_state()
        initialize(a, self.vocab, self.train, "lexical")
        initialize(b, self.vocab, self.train, "shuffled")
        self.assertEqual(random.getstate(), py_rng)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
        initial = self.embedding.weight
        torch.testing.assert_close(
            torch.cosine_similarity(a.weight, initial),
            torch.cosine_similarity(b.weight, initial),
        )
        self.assertFalse(torch.equal(a.weight, b.weight))

    def test_rejects_eval_rows(self):
        with self.assertRaises(ValueError):
            initialize(self.embedding, self.vocab, [dict(self.train[0], split="val")])

    def test_no_evidence(self):
        initial = self.embedding.weight.clone()
        for data in ([], self.train[:3], [self.train[0]] * 100):
            self.assertEqual(initialize(self.embedding, self.vocab, data)["changed"], 0)
        self.assertTrue(torch.equal(initial, self.embedding.weight))


if __name__ == "__main__":
    unittest.main()
