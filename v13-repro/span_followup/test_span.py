import re
import unittest
import torch

from span_exp import (CHARS, SCENARIOS, build, correct, encode, examples, generate,
                      inputs, swapped, trace)
from span_model import WordMemory
from memory import links
from mixed_data import _ITEMS


class TestSpan(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        torch.set_num_threads(1)
        self.model = build("span", len(CHARS))

    def test_causal_prefix(self):
        texts = ["a = 3\nb = a\na = 4\nЧто выведет print(b)?\nОтвет: 3",
                 "Сегодня чай на рынке купила Маша. Что купила Маша?\nОтвет: чай"]
        self.assertEqual(trace("a aa a "), ([2, 5, 7], [0, 0, 1]))
        self.assertEqual(trace("a aa a"), ([2, 5], [0, 0]))
        with torch.no_grad():
            for mode in ("span", "later", "timing", "window", "uniform"):
                full = self.model(*inputs(texts), mode)
                for i in (1, 2, 12, 21, 33, 39, 44, 49, 51):
                    part = self.model(*inputs([t[:i] for t in texts]), mode)
                    torch.testing.assert_close(full[:, :i], part)

    def test_prior_fixed_rule(self):
        # The compressed implementation reproduces the previous model
        # on identical weights, even for partial words and many repeats.
        old = WordMemory(len(CHARS))
        old.load_state_dict({k: self.model.state_dict()[k] for k in old.state_dict()})
        texts = [p for p,a in examples("val", 16)]
        x, table = inputs(texts)
        previous = torch.tensor([links(s) + [[0]*4]*(x.size(1)-len(s)) for s in texts])
        torch.testing.assert_close(self.model(x, table, "later"), old(x, previous, "later"))

    def test_splits(self):
        training = {p for p, _ in examples("train", 16384)}
        for layout in SCENARIOS:
            rows = examples("test", 1024, layout)
            self.assertEqual(swapped(swapped(rows)), rows)
            self.assertTrue(training.isdisjoint(p for p, _ in rows))
            for (p,a), (q,b) in zip(rows[::2], rows[1::2]):
                self.assertEqual(p.rsplit("Что ", 1)[0], q.rsplit("Что ", 1)[0])
                self.assertNotEqual(a,b)
                self.assertNotEqual(p,q)
                self.assertLessEqual(len(p+a),160)

    def test_question_and_swap(self):
        for layout in ("familiar", "mixed", "post", "long"):
            rows = examples("test", 1024, layout)
            both = rows + swapped(rows)
            self.assertEqual(len(set(both)), 1024)
            for prompt, answer in both:
                context, query = prompt.rsplit("Что купила ", 1)
                name = query.split("?")[0]
                clause, = [s for s in context.split(".") if name in s.split()]
                words = re.findall(r"\w+", clause)
                self.assertEqual([w for w in words if w in _ITEMS], [answer])
                gap = abs(words.index(name) - words.index(answer))
                if layout == "long":
                    self.assertEqual(gap, 7)
                else:
                    self.assertLessEqual(gap, 5)

    def test_free(self):
        records = examples("val", 16)
        generated, stopped = generate(self.model, "span", [p for p,_ in records])
        self.assertEqual(correct(self.model, "span", encode(records)),
                         [z and a == g for (_,a), g, z in zip(records, generated, stopped)])


if __name__ == "__main__":
    unittest.main()
