import ast
import random
import unittest
from unittest.mock import patch

import torch

from common import V10, partition, v10_load
from dataset import Sample, draw
from learn import loss, vary
from temporal import init, load, tokens


class TestMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.m, cls.c = load("varied-17.pt")

    def test_labels_and_split(self):
        rng = random.Random(9213)
        for split in ("train", "test"):
            for _ in range(100):
                group = draw(rng, split)
                self.assertEqual(partition(group[0].source), split)
                values = {}
                for line in ast.parse(vary(group[0], rng).source).body:
                    expr = line.value
                    values[line.targets[0].id] = (
                        str(expr.value) if isinstance(expr, ast.Constant) else values[expr.id]
                    )
                for r in group:
                    (name,) = [k for k in tokens(r.question) if k in values]
                    self.assertEqual(r.answer, values[name])
                    self.assertEqual(set(vars(r)), {"source", "question", "answer"})

    def test_gradient(self):
        m, c = init(83, single=True)
        rows = [
            Sample("x = 5\ny = x\nx = 3", "Чему равно y?", "5"),
            Sample("a = 1\nb = 2", "Что напечатает print(a)?", "1"),
        ]
        loss(m, c, rows).backward()
        for name, p in m.named_parameters():
            if name.startswith("router."):
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
            else:
                self.assertIsNone(p.grad)

    def test_stream(self):
        state = self.m.store(["item_21 = 4"])
        old = self.m.append(state, ["копия = (item_21)"])
        with patch("temporal.tokens", wraps=tokens) as spy:
            new = self.m.append(old, ["item_21 = 7"])
            self.assertEqual([x.args[0] for x in spy.call_args_list], ["item_21 = 7"])
        for memory, name, value in [(old, "item_21", "4"), (new, "копия", "4"), (new, "item_21", "7")]:
            ids, _, halt = self.m.ask(memory, [f"Чему равно {name}?"])
            self.assertTrue(halt.item())
            self.assertEqual(self.c.decode(ids[0].tolist()), value)

    def test_order(self):
        source = "foo = 7\nbar = foo\nfoo = 9"
        q = ["Что напечатает print(bar)?"]
        answers = []
        for live in (False, True):
            memory = self.m.store([source], live=live)
            ids, _n, _h = self.m.ask(memory, q)
            answers.append(self.c.decode(ids[0].tolist()))
        self.assertEqual(answers, ["7", "9"])

    def test_stop(self):
        memory = self.m.store(["temp = 6\ny = temp\nz = y\nk = z"]).select(
            torch.zeros(4, dtype=torch.long)
        )
        questions = [f"Что напечатает print({name})?" for name in ("temp", "y", "z", "k")]
        with patch.object(self.m.router, "advance", wraps=self.m.router.advance) as spy:
            _, reads, halt = self.m.ask(memory, questions)
            self.assertEqual([x.args[0].shape[0] for x in spy.call_args_list], [3, 2, 1])
        self.assertTrue(halt.all())
        self.assertEqual(reads.tolist(), [1, 2, 3, 4])
        _, reads, halt = self.m.ask(memory, questions, budget=2)
        self.assertEqual(halt.tolist(), [True, True, False, False])
        self.assertEqual(reads.tolist(), [1, 2, 2, 2])

    def test_batch_padding(self):
        a, b = "a = 9", "first = 1\na = 8\nx = ((a))"
        state = self.m.store([a, b])
        state = self.m.append(state, ["a = 5", "a = 4"])
        ids, _, halt = self.m.ask(state, ["Чему равно a?", "Чему равно x?"])
        self.assertTrue(halt.all())
        self.assertEqual([self.c.decode(row) for row in ids.tolist()], ["5", "8"])

    def test_text_frozen(self):
        old, _ = v10_load(V10 / "recurrent-17.pt")
        text = "Создай функцию convert(v). Сначала удвой, затем возьми модуль, затем прибавь три."
        x = torch.tensor([self.c.encode(text)])
        torch.testing.assert_close(old.generate(*old.encode(x)), self.m.generate(*self.m.encode(x)))


if __name__ == "__main__":
    unittest.main()
