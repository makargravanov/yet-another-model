"""Only deterministic local checks; no validation or held-out files required."""
import unittest
from unittest.mock import patch

import torch

from . import generate, models, tail, train


class TailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_only_second_penalty_changes(self):
        torch.manual_seed(17)
        ordinary = models.build("stencil", 474, 128)
        rng = torch.get_rng_state()
        torch.manual_seed(17)
        logtail = tail.build("stencil_tail", 474, 128)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(models.parameter_count(ordinary), models.parameter_count(logtail))
        for key, tensor in ordinary.state_dict().items():
            self.assertTrue(torch.equal(tensor, logtail.state_dict()[key]), key)
        x, y = torch.randint(3, 474, (2, 62)), torch.randint(3, 474, (2, 31))
        expected = ordinary(x, y)
        with patch.object(logtail, "second_penalty", side_effect=lambda p: p):
            self.assertTrue(torch.equal(expected, logtail(x, y)))
        actual = logtail(x, y)
        self.assertFalse(torch.equal(expected, actual))
        actual.square().mean().backward()
        self.assertGreater(logtail.source_rate.weight.grad.abs().max().item(), 0)
        self.assertGreater(logtail.target_rate[-1].weight.grad.abs().max().item(), 0)

    @torch.inference_mode()
    def test_cache_rolling_and_causality(self):
        torch.manual_seed(12)
        model = tail.build("stencil_tail", 340, width=48).eval()
        x = torch.randint(3, 340, (2, 120))
        x[0, 29:] = 0
        y = torch.randint(3, 340, (2, 41))
        expected = model(x, y)
        torch.testing.assert_close(expected[:1], model(x[:1, :29], y[:1]), atol=1e-5, rtol=1e-5)
        altered = y.clone()
        altered[:, 26:] = 3
        torch.testing.assert_close(expected[:, :26], model(x, altered)[:, :26])
        tape, state, chunks = model.encode(x), None, []
        for i, t in enumerate(y.split(1, dim=1), 1):
            logits, state = model.decode(tape, t, state)
            chunks.append(logits)
            self.assertEqual(state[0].size(1), min(i, 8))
            self.assertEqual(state[1].size(1), min(i, 8))
        torch.testing.assert_close(expected, torch.cat(chunks, 1), atol=1e-5, rtol=1e-5)

    def test_exact_preamble_and_bindings(self):
        from .common import encode_source
        from .lex import Vocabulary
        from .tail_stress import TEXT, block, shift
        prompt = "Write solve(x) for 247. Add 99."
        v = Vocabulary.fit([TEXT, prompt], symbols=8, min_count=1)
        binding = v.bindings(prompt)
        source = encode_source(v, prompt, binding)
        prefix = shift(source, block(v), 32)
        suffix = shift(source, block(v), -32)
        self.assertEqual(len(prefix), len(source) + 32)
        self.assertTrue(torch.equal(prefix[1:33], suffix[-33:-1]))
        self.assertTrue(torch.equal(prefix[33:], source[1:]))
        self.assertTrue(torch.equal(suffix[:-33], source[:-1]))
        self.assertEqual(v.decode(prefix.tolist(), binding), TEXT * 2 + prompt)
        self.assertEqual(v.decode(suffix.tolist(), binding), prompt + TEXT * 2)
        with self.assertRaises(ValueError):
            shift(source, block(v), 17)

    def test_restore_even_on_exception(self):
        before = train.build, generate.build
        with self.assertRaises(RuntimeError):
            with tail.factories():
                self.assertIs(train.build, tail.build)
                self.assertIs(generate.build, tail.build)
                raise RuntimeError("interrupted driver")
        self.assertEqual((train.build, generate.build), before)


if __name__ == "__main__":
    unittest.main()
