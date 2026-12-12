import unittest

import torch

from architecture.lex import BOS,EOS,Vocabulary
from architecture.models import build
from broad_mix.prefix_completion import complete_batch, public_prefix


class KnownPrefix(unittest.TestCase):
    def test_extract_strict_public_positional(self):
        for prompt,prefix in [
            ("Implement solve(x, next_val). Find the max.","def solve(x, next_val):\n"),
            ("Implement the Python function solve().","def solve():\n"),
            ("Find solve(x).",None),
            ("Write solve(x=1).",None),
        ]:
            self.assertEqual(public_prefix(prompt),prefix)

    def test_respect_total_output_budget(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        for family in ("stencil","rclock","rotary"):
            v=Vocabulary.fit(["Implement solve 7 7"])
            model=build(family,len(v.tokens),32).eval()
            x=torch.tensor([[BOS,15,EOS],[BOS,11,EOS]])
            known=torch.tensor([[BOS,20,21],[BOS,20,22]])
            out=complete_batch(model,x,known,4)
            self.assertEqual([o[:2] for o in out],[[20,21],[20,22]])
            self.assertTrue(all(2<len(o)<=4 for o in out))


if __name__=="__main__":
    unittest.main()
