import unittest
from unittest.mock import patch

import torch

from bench17 import suite
from fit17 import pack
from objects import ROOT, last_match, load, load_stop
from samples import batches
from session17 import Session
from transfer17 import histories

# isort: split
from bench16 import encode

CODE = "saved_count = 3\ncopy_item = saved_count\nsaved_count = 9\n"


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net = load(ROOT / "guided-17.pt")
        cls.stop = load_stop(ROOT / "guided-17.pt")
        cls.cases = suite()

    def stream(self, text):
        s = Session(self.net)
        s.feed(text)
        return s

    def test_equal_split(self):
        full = CODE + "print(copy_item)\n"
        s = self.stream(full)
        letters = Session(self.net)
        for c in full:
            letters.feed(c)
        for field in vars(s.state):
            torch.testing.assert_close(
                getattr(s.state, field), getattr(letters.state, field), rtol=3e-4, atol=2e-5
            )
        for t in (s, letters):
            t.think(3)
        torch.testing.assert_close(s.probabilities(), letters.probabilities(), rtol=2e-4, atol=2e-5)

    def test_reassign_fork(self):
        s = self.stream(CODE)
        self.assertEqual(s.state.keys.size(1), 3)
        self.assertGreater(float(s.state.edges[0, 1, 0]), 0.8)
        self.assertEqual(float(torch.triu(s.state.edges).abs().sum()), 0)
        orig = s.fork()
        with (
            patch.object(self.net.base, "scan", side_effect=AssertionError),
            patch.object(self.net.objects, "output", side_effect=AssertionError),
        ):
            self.assertIsNone(s.think(2))
        self.assertFalse(torch.equal(orig.state.work, s.state.work))
        for name, value in (("saved_count", "9\n"), ("copy_item", "3\n")):
            branch = s.fork()
            branch.feed(f"print({name})\n")
            branch.think()
            self.assertEqual(branch.generate(), value)
        torch.testing.assert_close(s.state.edges, orig.state.edges)
        for k, v in vars(s.base).items():
            torch.testing.assert_close(v, getattr(orig.base, k))

    def test_reassign_while_active(self):
        a, b, c = CODE.splitlines(True)
        s = self.stream(a + b)
        s.think()
        prev = s.fork()
        s.feed(c)
        torch.testing.assert_close(s.state.work[:, :2], prev.state.work)
        torch.testing.assert_close(s.state.pending[:, :2], prev.state.pending)
        torch.testing.assert_close(s.state.edges[:, :2, :2], prev.state.edges)
        s.feed("print(copy_item)\n")
        s.settle(self.stop)
        self.assertEqual(s.generate(), "3\n")

    def test_mixed_halting(self):
        rows = [self.cases[f"ask_{i}"][0][0] for i in range(4)]
        s = Session(self.net)
        s.ingest(encode(self.net.alpha, [f + q for f, q, _ in rows]))
        with patch.object(self.net.objects, "tick", wraps=self.net.objects.tick) as calls:
            count, capped = s.settle(self.stop)
        self.assertEqual(count.tolist(), [1, 2, 3, 4])
        self.assertFalse(capped.any())
        self.assertEqual([len(c.args[0].work) for c in calls.call_args_list], [4, 3, 2, 1])
        for i, (f, q, _) in enumerate(rows):
            branch = self.stream(f + q)
            branch.settle(self.stop)
            torch.testing.assert_close(
                branch.probabilities()[0], s.probabilities()[i], rtol=3e-4, atol=2e-5
            )

    def test_extra_depth(self):
        for d in (4, 6, 8):
            f, q, expected = self.cases[f"extra_{d}"][0][0]
            s = self.stream(f + q)
            n, cap = s.settle(self.stop, limit=4)
            self.assertTrue(cap.item())
            self.assertEqual(n.item(), 4)
            remaining, cap = s.settle(self.stop)
            self.assertFalse(cap.item())
            self.assertEqual(4 + remaining.item(), d + 1)
            self.assertEqual(s.generate(), expected)

    def test_last_match(self):
        p = torch.tensor([[[0.5, 0.4, 0.7]]])
        torch.testing.assert_close(last_match(p), torch.tensor([[[0.09, 0.12, 0.7]]]))
        self.assertEqual(last_match(p[:, :, :0]).numel(), 0)
        s = self.stream("a")
        s.think(2)
        self.assertTrue(torch.isfinite(s.probabilities()).all())
        with self.assertRaises(ValueError):
            s.think(-1)

    def test_training_causality(self):
        mem = self.net.objects
        rows = next(batches(17, 1))
        x, y, lengths = pack(self.net.alpha, rows)
        a, b = [
            mem.ingest(self.net.emb, torch.cat([x, t], 1), compact=False, lengths=lengths)
            for t in (y[:, :1], y[:, 1:])
        ]
        for item, _, _ in [a, b]:
            for _ in range(4):
                mem.tick(item)
        va, vb = mem.read(a[0]), mem.read(b[0])
        torch.testing.assert_close(va, vb)
        torch.testing.assert_close(a[1][:, :-1], b[1][:, :-1])
        mem.scores(self.net.emb, va).mean().backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in self.net.base.parameters()))
        for p in (mem.gru.weight_ih_l0, mem.flags.weight, mem.metric, mem.bias, mem.scale):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm(), 0)
        self.net.zero_grad(set_to_none=True)
        self.assertEqual(sum(p.numel() for m in (self.net, self.stop) for p in m.parameters()), 283913)

    def test_history_oracle(self):
        groups, depths = histories()
        self.assertEqual(len(depths), 512)
        for i, g in enumerate(groups):
            values = {}
            for line in g[0][0].splitlines():
                name, val = line.split(" = ")
                if val.isdigit():
                    values[name] = (val, 0)
                else:
                    root, d = values[val]
                    values[name] = (root, d + 1)
            self.assertEqual(len(values), 12)
            for j, (_, q, a) in enumerate(g):
                self.assertEqual(values[q[6:-2]], (a.strip(), depths[i * 4 + j]))
            self.assertGreaterEqual(depths[i * 4], 4)

    def test_depths_and_splits(self):
        held = {
            r[0] + r[1]
            for key in (
                "ask_3",
                "fresh",
                "prefix",
                "suffix",
                "middle",
                "anagram",
                "names",
                "full_names",
                "copy_and_reassign",
            )
            for g in self.cases[key]
            for r in g
        }
        for seed in (17, 83):
            for batch in batches(seed, 750):
                for row in batch:
                    self.assertNotIn(row.text, held)
                    self.assertEqual(len(row.text), len(row.labels))
                    self.assertLessEqual(sum(g[2] for g in row.labels), 7)
