import random
import unittest
from unittest.mock import patch

import torch

from corpus import MODES, OPS, Codec, evaluation, partition, train_example, unseen_pair
from evaluate import behavioral, signature
from model import SLOTS, D, make_model
from predict import predict
from run import batch


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(9000)
        cls.codec = Codec.from_train()
        cls.data = evaluation(16)

    def test_roundtrip(self):
        for text in ["Задача🙂\tx\n    ~ξ  != 4", "", "    ", "a  +  b"] + [
            s for rows in self.data.values() for r in rows for s in (r.first, r.late, r.answer)
        ]:
            self.assertEqual(self.codec.decode(self.codec.encode(text)), text)

    def test_translation_split(self):
        def check(r, mode, kind, split):
            code = r.answer if mode == "write" else r.first.split("\n", 1)[1]
            steps = (r.first if mode == "write" else r.answer).split("Сначала ")[1][:-1]
            ids = [[s for s, _ in OPS].index(s) for s in steps.split(", затем ")]
            self.assertEqual(partition(code), split)
            self.assertEqual(unseen_pair(ids), kind == "pair")
            self.assertEqual(len(ids) == 4, kind == "long")
            signature(code)

        rng = random.Random(100)
        for mode in MODES[:2]:
            for _ in range(500):
                check(train_example(rng, mode), mode, "known", "train")
            for kind in ("known", "pair", "long"):
                for r in self.data[mode + "_" + kind]:
                    check(r, mode, kind, "test")

    def test_pair_labels(self):
        for depth in range(4):
            rows = self.data[f"print_{depth}"]
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a.first, b.first)
                self.assertEqual(partition(a.first), "test")
                self.assertNotEqual(a.answer, b.answer)
                bindings = {}
                for line in a.first.splitlines():
                    key, val = line.split(" = ")
                    bindings[key] = bindings.get(val, val)
                for r in (a, b):
                    name = r.late.split("(")[1].split(")")[0]
                    self.assertEqual(bindings[name], r.answer)

    def test_metric(self):
        a = "def f(x):\n    return (x * 2)"
        self.assertTrue(behavioral("def f(x): return x + x", a))
        self.assertFalse(behavioral("def f(x): return x", a))
        self.assertFalse(behavioral("def f(x): return other_function(x)", a))
        self.assertFalse(behavioral("def g(x): return x * 2", a))

    @torch.no_grad()
    def test_delayed_and_causal(self):
        x, y, p, _ = batch(self.codec, self.data["print_0"][:2])
        for kind in ("dense", "graph", "recurrent"):
            model = make_model(kind, self.codec.size).eval()
            mem, mask = model.encode(x, y)
            original = model.decode(mem, mask, p)
            p2 = p.clone()
            p2[:, 1] = 77
            torch.testing.assert_close(original[:, 0], model.decode(mem, mask, p2)[:, 0])
            self.assertTrue(torch.isfinite(original).all())
            if kind != "dense":
                state = model.observe(x)[2]
                self.assertEqual((state[0] if kind == "recurrent" else state).shape, (2, SLOTS, D))
                torch.testing.assert_close(mem, model.observe(y, state)[0])
                with patch.object(model, "observe", wraps=model.observe) as spy:
                    predict(model, self.codec, "z = 1", "Что напечатает print(z)?", limit=2)
                self.assertEqual(spy.call_count, 2)
                self.assertEqual(
                    spy.call_args.args[0][0].tolist(),
                    [Codec.SEP] + self.codec.encode("Что напечатает print(z)?"),
                )

    @torch.no_grad()
    def test_padding(self):
        x, _, prefix, _ = batch(self.codec, self.data["write_known"][:3])
        for kind in ("dense", "graph", "recurrent"):
            model = make_model(kind, self.codec.size).eval()
            longer = torch.nn.functional.pad(x, (0, 7))
            torch.testing.assert_close(
                model(x, None, prefix), model(longer, None, prefix), atol=1e-5, rtol=1e-4
            )

    @torch.no_grad()
    def test_streaming_gru(self):
        model = make_model("recurrent", self.codec.size).eval()
        transformer_layers = (torch.nn.TransformerEncoderLayer, torch.nn.TransformerDecoderLayer)
        self.assertFalse(any(isinstance(m, transformer_layers) for m in model.modules()))
        x, _, _, _ = batch(self.codec, self.data["write_known"][:4])
        mem, mask = model.encode(x)
        prefix = torch.full((len(x), 1), self.codec.START)
        result = model.generate(mem, mask, limit=8)
        for token in result.unbind(1):
            step = model.decode(mem, mask, prefix)[:, -1].argmax(1)
            torch.testing.assert_close(token, step)
            prefix = torch.cat((prefix, step[:, None]), 1)

    @torch.no_grad()
    def test_state_reuse(self):
        model = make_model("recurrent", self.codec.size).eval()
        x, y, _, _ = batch(self.codec, self.data["print_0"][:2])
        state = model.observe(x)[2]
        snapshot = tuple(t.clone() for t in state)
        model.observe(y, state)
        torch.testing.assert_close(state, snapshot)
        self.assertEqual(state[0].untyped_storage().nbytes(), 2 * SLOTS * D * 4)
        self.assertEqual(state[1].shape, (2, D, D))

    def test_gradients(self):
        rows = self.data["print_1"][:4]
        inputs = batch(self.codec, rows)
        for kind in ("graph", "recurrent"):
            model = make_model(kind, self.codec.size)
            scores = model(*inputs[:3])
            scores[:, 0, 70].sum().backward()
            for p in (model.encoder.keep, model.encoder.initial, model.encoder.tree.weight):
                self.assertGreater(p.grad.abs().sum(), 0)
            if kind == "recurrent":
                self.assertGreater(model.value.weight.grad.abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
