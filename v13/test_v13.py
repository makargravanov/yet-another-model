import hashlib
import itertools
import json
import random
import unittest
from pathlib import Path

import torch

from corpus import Alphabet, Sampler, books
from evaluate import blocks
from generate import Session
from mixed import FUNCS, NAMES, OPS, examples, function_example, labeled, split
from networks import DEGREE, GraphLM, PlainGRU, build, previous
from spacing import render
from stress import variants
from words import compare


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(1213)
        cls.alpha = Alphabet.from_train(books("train").values())

    def test_hashes_and_alphabet(self):
        manifest = json.loads(Path("corpus.json").read_text())
        self.assertEqual(len({b["sha256"] for b in manifest}), len(manifest))
        for part in ("train", "dev", "test"):
            texts = books(part)
            for b in manifest:
                if b["split"] != part:
                    continue
                text = texts[b["name"]]
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), b["sha256"])
                self.assertFalse(set(text) - set(self.alpha.chars))

    def test_blocks(self):
        for size in (2, 96, 97, 98, 192, 193, 194, 5000):
            ids = torch.arange(size)
            pieces = list(blocks(ids))
            self.assertTrue(all(x.shape[1] <= 97 for x in pieces))
            self.assertTrue(torch.equal(torch.cat([x[:, 1:].flatten() for x in pieces]), ids[1:]))

    def test_context_is_causal(self):
        prefix = torch.randint(1, 9, (3, 37))
        suffix = torch.randint(1, 9, (3, 23))
        for name in ("graph", "transformer", "gru"):
            m = build(name, self.alpha.size).eval()
            torch.testing.assert_close(
                m(prefix), m(torch.cat((prefix, suffix), 1))[:, :37], atol=1e-5, rtol=1e-4
            )

    def test_edges(self):
        data = torch.randint(1, 12, (6, 111))
        links = previous(data)
        for row, idx in zip(data.tolist(), links.tolist()):
            for i, token in enumerate(row):
                wanted = [j for j in range(i - 1, -1, -1) if row[j] == token]
                self.assertEqual((wanted + [-1] * DEGREE)[:DEGREE], idx[i])

    @torch.no_grad()
    def test_incremental(self):
        text = "— А вы? Кто у Лены? ххххххх. " * 5 + "\na = 4\nb = 8\nprint(a)\n"
        ids = self.alpha.encode(text)
        for cls in (GraphLM, PlainGRU):
            m = cls(self.alpha.size).eval()
            for links in (True, False) if cls is GraphLM else (True,):
                full = m(torch.tensor([ids]), **({"links": links} if cls is GraphLM else {}))
                s = Session(m, self.alpha, links)
                for pos in range(0, len(ids), 17):
                    s.feed(text[pos : pos + 17])
                    torch.testing.assert_close(
                        s.logits, full[0, min(pos + 17, len(ids)) - 1], atol=1e-5, rtol=1e-4
                    )
                self.assertTrue(all(len(hist) <= DEGREE for hist in s.state.records.values()))
                self.assertLessEqual(len(s.state.pending), 4)

    def test_same_batches(self):
        texts = ["а" * 245, "б" * 359]
        s = Sampler(self.alpha, texts, 12)
        t = Sampler(self.alpha, texts, 12)
        for _ in range(25):
            batch = s.sample(16, 96)
            self.assertTrue(torch.equal(batch, t.sample(16, 96)))
            self.assertTrue((batch[:, 0:1] == batch).all())

    def test_structured_data(self):
        rng = random.Random(434)
        for task in ("story", "code"):
            for part in ("train", "test"):
                groups = examples(rng, task, 64, part)
                for g in groups:
                    self.assertEqual(g[0][0], g[1][0])
                    self.assertNotEqual(g[0][-1], g[1][-1])
                    self.assertEqual(split(g[0][0]), part)
                _x, y = labeled(self.alpha, groups)
                for labels, (facts, q, answer) in zip(y, itertools.chain.from_iterable(groups)):
                    self.assertEqual(self.alpha.decode(labels[labels != -100].tolist()), answer)
                    self.assertEqual(int(labels.ne(-100).nonzero()[0]), len(facts + q) - 1)

    def test_function_lengths(self):
        for f, a, i, j in itertools.product(FUNCS, NAMES, range(len(OPS)), range(len(OPS))):
            row = function_example(f, a, i, j)
            self.assertLessEqual(len("".join(row)), 97)
            self.assertEqual(self.alpha.decode(self.alpha.encode(row[2])), row[2])

    def test_word_metric(self):
        text = "Он ел хлеб, был сыт."
        self.assertEqual(
            list(compare(text, text[1:])), [("ел", True), ("хлеб", True), ("был", True), ("сыт", True)]
        )
        pred = "Он елахлеб. бил сыт!"[1:]
        self.assertFalse(next(iter(compare(text, pred)))[1])
        pred = "Он ем хлеб. бил сыт!"[1:]
        self.assertEqual(
            list(compare(text, pred)), [("ел", False), ("хлеб", True), ("был", False), ("сыт", True)]
        )
        self.assertEqual(list(compare(" сон", "сон")), [])

    def test_spacing_and_identifiers(self):
        rows = [("a = 3\nb = 8\n", "print(a)\n", "3\n"), ("a = 3\nb = 8\n", "print(b)\n", "8\n")]
        for (f, q, a), (_, original_q, original_a) in zip(render(rows, ["=", " = "]), rows):
            self.assertEqual(f, "a=3\nb = 8\n")
            self.assertEqual((q, a), (original_q, original_a))
        for group in variants()["code_renamed"]:
            for f, q, a in group:
                self.assertEqual(q, f"print({q[6]})\n")
                self.assertIn(f"{q[6]} = {a}", f)

    def test_gradients(self):
        m = GraphLM(self.alpha.size)
        m(torch.randint(0, 7, (3, 51))).square().mean().backward()
        for p in (m.kv.weight, m.update.weight, m.recency, m.first.weight_hh_l0):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
