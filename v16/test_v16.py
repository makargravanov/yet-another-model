import unittest
from unittest.mock import patch

import torch

from bench16 import encode, scenarios, swapped
from session16 import Session
from train16 import batches
from workspace import ROOT, Stopper, load, load_stopper

# isort: split
from mixed import split

CODE = "n = 8\nk = 9\nx = n\ny = k\nb = y\nz = x\na = z\nv = b\n"


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model, cls.alpha = load(ROOT / "write-17.pt")
        cls.stopper = load_stopper(ROOT / "write-17.pt")

    def stream(self, text):
        s = Session(self.model, self.alpha)
        s.feed(text)
        return s

    def test_frozen_and_differentiable(self):
        model = self.model
        self.assertEqual(sum(p.numel() for p in model.base.parameters()), 276390)
        self.assertEqual(sum(p.numel() for p in model.writer.parameters()), 9667)
        self.assertEqual(sum(p.numel() for p in Stopper().parameters()), 85)
        ids = encode(self.alpha, ["y = 3\nx = y\nprint(x)\n"])
        state = model.writer.ingest(model.emb, ids)
        model.run(state, 4)
        pred = model.writer.log_probs(model.emb, state, model.base(ids)[:, -1])
        loss = -pred[0, self.alpha.encode("3")[0]]
        loss.backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.base.parameters()))
        for p in model.writer.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(model.writer.transform.weight.grad.norm(), 0)
        model.zero_grad(set_to_none=True)

    def test_fragmentation(self):
        text = CODE + "print(a)\n"
        whole = self.stream(text)
        pieces = self.stream(text[:1])
        for c in text[1:]:
            pieces.feed(c)
        for field in ("edges", "query", "address", "work", "seen", "hidden"):
            torch.testing.assert_close(getattr(pieces.workspace, field), getattr(whole.workspace, field))
        for s in (whole, pieces):
            s.think(4)
        torch.testing.assert_close(pieces.probabilities(), whole.probabilities(), atol=2e-4, rtol=1e-5)

    def test_silent_branching(self):
        s = self.stream(CODE)
        snapshot = s.fork()
        with (
            patch.object(self.model.base, "scan", side_effect=AssertionError),
            patch.object(self.model.writer, "log_probs", side_effect=AssertionError),
        ):
            self.assertIsNone(s.think(3))
        for k in vars(snapshot.base):
            torch.testing.assert_close(getattr(s.base, k), getattr(snapshot.base, k))
        self.assertFalse(torch.equal(s.workspace.work, snapshot.workspace.work))
        original = s.workspace.work.clone()
        for name, digit in zip("av", "89"):
            branch = s.fork()
            branch.feed(f"print({name})\n")
            branch.think(1)
            self.assertEqual(branch.generate(), digit + "\n")
        torch.testing.assert_close(s.workspace.work, original)

    def test_intervention(self):
        s = self.stream(CODE)
        t = self.stream(swapped(CODE))
        for item in (s, t):
            item.think(3)
        s.workspace.work = t.workspace.work.clone()
        s.feed("print(a)\n")
        s.think(1)
        self.assertEqual(s.generate(), "9\n")

    def test_read_only_can_move(self):
        s = Session(*load(ROOT / "read-17.pt"))
        s.feed(CODE + "print(a)\n")
        old = s.workspace.work.clone()
        cursor = s.workspace.cursor.clone()
        s.think(4)
        torch.testing.assert_close(old, s.workspace.work)
        self.assertFalse(torch.equal(cursor, s.workspace.cursor))

    def test_live_subset(self):
        prompts = [CODE + f"print({n})\n" for n in "nkxybzav"]
        batch = Session(self.model, self.alpha)
        batch.ingest(encode(self.alpha, prompts))
        query = batch.workspace.query.clone()
        with patch.object(self.model.writer, "tick", wraps=self.model.writer.tick) as calls:
            counts, capped = batch.settle(self.stopper)
        self.assertFalse(capped.any())
        self.assertGreater(len(counts.unique()), 1)
        self.assertEqual(sum(len(c.args[0].reader) for c in calls.call_args_list), counts.sum().item())
        torch.testing.assert_close(query, batch.workspace.query)
        for i, prompt in enumerate(prompts):
            s = self.stream(prompt)
            steps, _ = s.settle(self.stopper)
            self.assertEqual(counts[i], steps.item())
            torch.testing.assert_close(
                s.probabilities()[0], batch.probabilities()[i], atol=3e-4, rtol=1e-5
            )

    def test_budget(self):
        s = self.stream(CODE)
        counts, capped = s.settle(lambda x: -torch.ones(len(x)), limit=2)
        self.assertEqual(counts.tolist(), [2])
        self.assertTrue(capped.item())
        with self.assertRaises(ValueError):
            s.think(-1)

    def test_data_splits(self):
        data = scenarios()
        for name in ("ask_3", "extra_8"):
            for group in data[name]:
                program = group[0][0]
                self.assertEqual(split("".join(program.splitlines(True)[:2])), "test")
                self.assertEqual(len(program.splitlines()), 8 if name == "ask_3" else 18)
                self.assertNotEqual(group[0][2], group[1][2])
                self.assertEqual(
                    len({line[0] for line in program.splitlines()}), len(program.splitlines())
                )
        for depth, rows in batches(17, 850):
            self.assertLessEqual(depth, 2)
            for f, _, _ in rows:
                initial = "".join(line[0] + " = " + line[-1] + "\n" for line in f.splitlines()[:2])
                self.assertEqual(split(initial), "train")
