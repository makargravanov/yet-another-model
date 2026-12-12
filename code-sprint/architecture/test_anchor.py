"""Offline checks for explicit-signature-only source coordinate inference."""
import unittest

import torch

from . import anchor, models
from .anchor_eval import WORDS, perturb
from .common import encode_source
from .lex import Vocabulary
from .tail_address import OffsetTape


class AnchorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.clean = "Write solve(x) for an integer. Return it."
        self.vocab = Vocabulary.fit([self.clean, *WORDS, "\n"], min_count=1, symbols=8)
        self.center, counts = anchor.calibrate(self.vocab, [self.clean, self.clean + " solve(x)"])
        self.assertEqual(self.center, 3)
        self.assertEqual(counts, {3:1})

    def offset(self, prompt):
        v = self.vocab
        ids = encode_source(v, prompt, v.bindings(prompt))
        return anchor.displacement(v, prompt, ids.tolist(), self.center)

    def test_only_unique_plain_signature(self):
        for prompt in ("Return solve(x).", "Do not call solve(x).", "Write solve(x, x).",
                       "Write solve(else).", "Write solve(x=1).", "Write solve(x). solve(y).",
                       "Write solve(x) instead of solve (x).", "Implement solve(a, solve).",
                       "Write solve(x) with solve as a variable."):
            with self.subTest(prompt=prompt):
                self.assertIsNone(self.offset(prompt))
        self.assertEqual(self.offset("Write solve(x, y)."), 0)
        self.assertEqual(self.offset("Write solve()."), 0)
        self.assertEqual(self.offset("Write solve(x)."), 0)
        self.assertRaises(ValueError, anchor.calibrate, self.vocab, ["Return x."])

    def test_positions_without_boundary_metadata(self):
        for variant in ("prefix16", "prefix32", "prefix128"):
            self.assertEqual(self.offset(perturb(self.clean, variant)), int(variant[6:]))
        self.assertEqual(self.offset(perturb(self.clean, "mid32")), 0)
        self.assertEqual(self.offset(perturb(self.clean, "suffix32")), 0)
        self.assertIsNone(self.offset(perturb(self.clean, "prefix32") + " Write solve(y)."))
        self.assertGreater(self.offset(perturb(self.clean, "unfamiliar")), 0)

    @torch.inference_mode()
    def test_only_coordinates_change_and_oracle_matches(self):
        v = self.vocab
        base = models.build("stencil", len(v.tokens), 48).eval()
        clean = encode_source(v, self.clean, {})[None, :]
        filler = encode_source(v, WORDS[0] + "\n\n", {})[1:-1]
        prefixed = torch.cat((clean[:, :1], filler.repeat(4)[None, :], clean[:, 1:]), 1)
        both = prefixed.repeat(2, 1)
        tape = base.encode(both)
        adjusted = anchor.Anchored(base, [0, 32]).encode(both)
        for t, u in zip(tape[:-1], adjusted[:-1]):
            self.assertTrue(torch.equal(t, u))
        self.assertTrue(torch.equal(tape[-1][0], adjusted[-1][0]))
        expected = OffsetTape(base, filler, compensate=True).encode(both)
        self.assertTrue(torch.equal(expected[-1][1], adjusted[-1][1]))
        self.assertFalse(torch.equal(adjusted[-1][1], tape[-1][1]))
        shifted = OffsetTape(base, filler, compensate=False).encode(clean)[-1]
        ticks = tape[-1][1, 0, 32] - tape[-1][1, 0, 0]
        torch.testing.assert_close(shifted, base.encode(clean)[-1] + ticks)


    @torch.inference_mode()
    def test_rotary_phases_and_zero_offset(self):
        from .anchor_rotary import recenter_key, RotaryAnchor
        torch.manual_seed(302)
        for kind in ("rotary", "rclock"):
            model = models.build(kind, 474, 128).eval()
            x = torch.randint(3, 474, (2, 52))
            before = model.encode(x)
            after = RotaryAnchor(model, [0, 32]).encode(x)
            self.assertTrue(torch.equal(before[1], after[1]))
            for src, dst in zip(before[0], after[0]):
                self.assertTrue(torch.equal(src[1], dst[1]))
                self.assertTrue(torch.equal(src[0][0], dst[0][0]))
            if model.clock:
                d = before[-1][1, 0, 32] - before[-1][1, 0, 0]
                torch.testing.assert_close(after[-1][1], before[-1][1] - d)
                self.assertTrue(torch.equal(before[-1][0], after[-1][0]))
            attn = model.decoder[0].cross
            raw = torch.randn(2, 4, 52, 22)
            end = recenter_key(attn, attn.rotate(raw, 0), torch.tensor([0, 32]))
            torch.testing.assert_close(end[1:,:,32:], attn.rotate(raw[1:,:,32:], 0),
                                       rtol=1e-5, atol=1e-5)
            # Negative positions preserve relative dot products, too.
            torch.testing.assert_close(end @ end.mT, attn.rotate(raw, 0) @ attn.rotate(raw, 0).mT,
                                       rtol=1e-5, atol=1e-5)

if __name__ == "__main__":
    unittest.main()

