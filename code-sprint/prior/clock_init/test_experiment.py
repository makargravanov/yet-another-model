from copy import deepcopy
import unittest

import torch

from architecture import train
from .experiment import initialize, source_bias, totals


class ClockInitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"split": "train", "prompt": "take 23", "code": "x=23"},
            {"split": "train", "prompt": "divide x by 2 then add 3", "code": "x=2+3"},
        ]
        self.vocab = train.Vocabulary.fit(
            [x[k] for x in self.rows for k in ("prompt", "code")], min_count=1, symbols=8)
        self.model = train.build("clock", len(self.vocab.tokens), 32)

    def test_only_two_bias_entries_differ(self):
        other = deepcopy(self.model)
        initialize(self.model, 0)
        initialize(other, source_bias(5, 3))
        changed = [key for key, tensor in self.model.state_dict().items()
                   if not torch.equal(tensor, other.state_dict()[key])]
        self.assertEqual(changed, ["source_rate.bias", "target_rate.1.bias"])
        self.assertTrue(all(p.requires_grad for p in other.parameters()))

    def test_summed_endpoints_match_at_start(self):
        xs, ys = train.batch([train.encode_pair(self.vocab, r) for r in self.rows])
        src, tgt = totals(self.vocab, self.rows)
        self.assertEqual(src, int(xs.ne(0).sum()))
        self.assertEqual(tgt, int(ys[:, 1:].ne(0).sum()))
        initialize(self.model, source_bias(src, tgt))
        _, s, t = self.model(xs, ys[:, :-1], addresses=True)
        a = train.terminal(s, xs).sum()
        b = train.terminal(t, ys[:, 1:]).sum()
        torch.testing.assert_close(a, b)
        self.assertNotEqual(src, tgt)

    def test_unit_rates_and_rationale(self):
        self.assertAlmostEqual(source_bias(10, 10), 0.0)
        self.assertAlmostEqual(source_bias(7, 5), -source_bias(5, 7))
        self.assertLess(source_bias(7, 5), 0.0)
        with self.assertRaises(ValueError):
            source_bias(100, 1)
        with self.assertRaises(ValueError):
            totals(self.vocab, [dict(self.rows[0], split="val")])


if __name__ == "__main__":
    unittest.main()
