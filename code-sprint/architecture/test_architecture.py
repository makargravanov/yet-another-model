"""Small CPU invariants; no training/test split access, no Python execution of model code."""
import random
import unittest

import torch

from .common import continuation_batches, encode_pair, shuffled_batches
from .generate import generate
from .lex import BOS, EOS, Vocabulary
from .models import build, parameter_count
from .perturb import SourceVariations
from .train import learn, terminal

KINDS = ("memory", "nocursor", "clock", "diagonal", "paced", "dual", "stencil", "transformer", "rotary", "rclock")


class LexerTests(unittest.TestCase):
    def test_roundtrip(self):
        text = "def solve(x1):\n    return x1**2 + 114 # привет 🧠\t\n"
        for symbols in (0, 3):
            vocab = Vocabulary.fit(["def solve(x):"] * 2, symbols=symbols)
            slots = vocab.bindings("add 114, subtract 21. Command x1.")
            self.assertEqual(vocab.decode(vocab.encode(text, slots), slots), text)
            self.assertEqual(vocab.decode([BOS, EOS, 4], slots), "")

    def test_prompt_only_binding(self):
        vocab = Vocabulary.fit(["plus 17"] * 2, symbols=3)
        prompt = "plus 17 then 3377 then 17"
        slots = vocab.bindings(prompt)
        self.assertEqual(set(slots), {"17", "3377"})
        self.assertEqual(vocab.encode("3377", slots), [slots["3377"]])
        self.assertEqual(vocab.decode(vocab.encode("127", slots), slots), "127")
        x1, y1 = encode_pair(vocab, dict(prompt=prompt, code="return 17"))
        x2, y2 = encode_pair(vocab, dict(prompt=prompt, code="return 923"))
        self.assertTrue(torch.equal(x1, x2))
        self.assertFalse(torch.equal(y1, y2))

    def test_augmentations_preserve_operations_and_targets(self):
        text = "Write f(x): add 114. Return x."
        vocab = Vocabulary.fit([text] * 2, symbols=3)
        slots = vocab.bindings(text)
        pair = encode_pair(vocab, {"prompt": text, "code": "return 114"})
        move = SourceVariations(vocab, seed=2, move_header=1.0, byte_rate=1.0)
        x, y = next(shuffled_batches([pair], 1, random.Random(7), move))
        self.assertEqual(vocab.decode(x[0].tolist(), slots), "add 114. Return x. Write f(x).")
        self.assertTrue(torch.equal(y[0], pair[1]))
        self.assertEqual((move.moved, move.decomposed), (1, 3))
        self.assertEqual(vocab.decode(pair[0].tolist(), slots), text)

    def test_pretrain_and_batch_boundaries(self):
        vocab = Vocabulary.fit(["0123456789"] * 2)
        pre = continuation_batches(vocab, [{"text": "0123456789"}], 1, random.Random(1), 5)
        x, y = next(pre)
        self.assertEqual(vocab.decode(x[0].tolist()), "01234")
        self.assertEqual(vocab.decode(y[0].tolist()), "56789")
        self.assertNotEqual(y[0, -1].item(), EOS)
        data = [encode_pair(vocab, dict(prompt=str(i), code="3")) for i in range(7)]
        stream = shuffled_batches(data, 3, random.Random(9))
        ids = [row[1].item() for _ in range(3) for row in next(stream)[0]]
        self.assertEqual(len(set(ids)), len(data))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(12)

    def test_parameter_parity(self):
        for size in (405, 1024):
            n = parameter_count(build("memory", size))
            for kind in KINDS:
                self.assertLess(abs(parameter_count(build(kind, size)) / n - 1), 0.003)

    @torch.inference_mode()
    def test_padding_causality_and_cache(self):
        source = torch.tensor([[1, 21, 22, 2, 0, 0], [1, 39, 38, 31, 90, 2]])
        prefix = torch.tensor([[1, 7, 9, 8, 6], [1, 10, 9, 2, 0]])
        alt = prefix.clone()
        alt[:, 3:] = 14
        for kind in KINDS:
            with self.subTest(kind=kind):
                m = build(kind, 340, width=48).eval()
                full = m(source, prefix)
                short = m(source[:1, :4], prefix[:1])
                torch.testing.assert_close(full[:1], short, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(full[:, :3], m(source, alt)[:, :3], atol=1e-5, rtol=1e-5)
                mem, state, chunks = m.encode(source), None, []
                for token in prefix.split(1, dim=1):
                    result, state = m.decode(mem, token, state)
                    chunks.append(result)
                torch.testing.assert_close(full, torch.cat(chunks, 1), atol=1e-5, rtol=1e-5)

    def test_address_loss_preserves_predictions_and_is_trainable(self):
        src = torch.tensor([[1, 21, 22, 2, 0, 0], [1, 39, 38, 31, 90, 2]])
        code = torch.tensor([[1, 7, 9, 8, 2], [1, 10, 9, 2, 0]])
        for kind in ("clock", "paced", "dual", "stencil", "rclock"):
            with self.subTest(kind=kind):
                m = build(kind, 340, width=48)
                logits, source, target = m(src, code[:, :-1], addresses=True)
                torch.testing.assert_close(logits, m(src, code[:, :-1]))
                self.assertEqual(source.shape, src.shape)
                self.assertEqual(terminal(target, code[:, 1:])[1], target[1, 2])
                optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)
                nll, count, mse = learn(m, optimizer, src, code, 1e-3, 0.1)
                self.assertEqual(count, 7)
                self.assertGreater(nll, 0)
                self.assertGreater(mse, 0)
                self.assertGreater(m.source_rate.weight.grad.abs().max().item(), 0.0)

    def test_free_generation_uses_prompt_only(self):
        v = Vocabulary.fit(["hi 20"] * 2, symbols=2)
        model = build("memory", len(v.tokens), width=48).eval()
        inputs = [dict(id="a", prompt="hi 20", code="def solve(x): pass"),
                  dict(id="b", prompt="hi 20", code="return unrelated", cases=[None])]
        result, _ = generate(model, v, inputs, max_new_tokens=8)
        self.assertEqual(result[0]["code"], result[1]["code"])
        self.assertEqual(list(result[0]), ["id", "code"])


if __name__ == "__main__":
    unittest.main()
