import random
import unittest
from unittest.mock import patch

import torch

from adaptive import init, load, texts
from base import V10, partition, v10_load
from stress import switch
from tasks import NAMES, memory_ids, test_pairs, train_case
from train import batch, loss


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model, cls.codec = load("reader-17.pt")

    def test_depth_and_split(self):
        rng = random.Random(2437)
        seen = set()
        for _ in range(500):
            row = train_case(rng)
            seen.add(len(row.path) - 2)
            self.assertEqual(partition(row.source), "train")
            self.assertTrue(all(len(memory_ids(self.codec, s)) == 1 for s in row.path))
        self.assertEqual(seen, set(range(5)))
        self.assertEqual(len({memory_ids(self.codec, n)[0] for n in NAMES}), len(NAMES))

    def test_paths(self):
        for d in (0, 1, 4, 10):
            for pair in test_pairs(d, n=24):
                self.assertEqual(partition(pair[0].source), "test")
                self.assertNotEqual(pair[0].answer, pair[1].answer)
                self.assertEqual(pair[0].source, pair[1].source)
                cases = list(pair)
                if d == 10 and (other := switch(pair)) is not None:
                    cases.append(other)
                    self.assertNotEqual(other.answer, pair[0].answer)
                    self.assertEqual(other.question, pair[0].question)
                for case in cases:
                    values = {}
                    for line in case.source.splitlines():
                        name, rhs = line.split(" = ")
                        values[name] = (name, rhs) if rhs.isnumeric() else (name, *values[rhs])
                    self.assertEqual(values[case.path[0]], case.path)
                    self.assertEqual(len(case.path), d + 2)

    @torch.no_grad()
    def test_unchanged_translation(self):
        v10, _ = v10_load(V10 / "recurrent-17.pt")
        for name, value in v10.state_dict().items():
            if name != "value.weight":
                self.assertTrue(torch.equal(self.model.state_dict()[name], value))
        for text in [
            "Создай функцию convert(v). Сначала удвой, затем возьми модуль, затем прибавь три.",
            "Опиши шаги функции.\ndef update(a):\n    return ((a + 3) ** 2)",
        ]:
            x = torch.tensor([self.codec.encode(text)])
            self.assertTrue(
                torch.equal(v10.generate(*v10.encode(x)), self.model.generate(*self.model.encode(x)))
            )

    @torch.no_grad()
    def test_stop_and_reuse(self):
        m = self.model
        code = "a = 5\nb = a\nc = b\nd = c"
        state = m.store(texts(self.codec, [code]))
        self.assertEqual([tuple(t.shape) for t in state], [(1, 8, 96), (1, 96, 96)])
        saved = tuple(t.clone() for t in state)
        questions = texts(self.codec, [f"Что напечатает print({name})?" for name in "abcd"])
        expanded = tuple(t.expand(4, -1, -1) for t in state)
        with patch.object(m.reader, "step", wraps=m.reader.step) as spy:
            memory, mask, stats = m.answer_state(questions, expanded)
        self.assertEqual([call.args[0].shape[0] for call in spy.call_args_list], [4, 3, 2, 1])
        self.assertEqual(stats["reads"].tolist(), [1, 2, 3, 4])
        self.assertTrue(stats["halted"].all())
        self.assertEqual(
            [self.codec.decode(ids) for ids in m.generate(memory, mask).tolist()], ["5"] * 4
        )
        torch.testing.assert_close(state, saved)

    @torch.no_grad()
    def test_cap(self):
        r = test_pairs(10, n=1)[0][0]
        m = self.model
        state = m.store(texts(self.codec, [r.source]))
        q = texts(self.codec, [r.question])
        for budget, expected in [(1, False), (5, False), (11, True), (16, True)]:
            _, _, stats = m.answer_state(q, state, budget=budget)
            self.assertEqual(stats["reads"].item(), min(budget, 11))
            self.assertEqual(stats["halted"].item(), expected)

    def test_gradient(self):
        model, codec = init(17)
        rng = random.Random(17)
        score = loss(model, *batch(codec, [train_case(rng) for _ in range(12)]))
        score.backward()
        for name, p in model.named_parameters():
            if name.startswith("reader."):
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
            else:
                self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
