import itertools
import unittest
from dataclasses import fields

import torch

from memory import KEY, MEM, ROOT, DeltaLM, State, load

# isort: split
from generate import Session
from mixed import FUNCS, NAMES, OPS, function_example, labeled, split
from tasks import test_groups as original_groups

from benchmark import tests as groups
from compositions import rollout, suite
from sample import feed


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(100)
        cls.net, cls.alpha = DeltaLM.from_prose(17)
        cls.net.eval()
        cls.inputs = torch.randint(cls.alpha.size, (3, 101))

    def test_all_novel_pairs_excluded(self):
        suite_rows = list(itertools.chain.from_iterable(suite()))
        novel = {row[2] for row in suite_rows}
        self.assertEqual(len(novel), 384)
        self.assertEqual(sum(split(a) == "test" for a in novel), 65)
        # Compare emitted programs including names, independently of hashing.
        familiar = {
            function_example(f, a, i, j)[2]
            for f, a, i, j in itertools.product(FUNCS, NAMES, range(len(OPS)), range(len(OPS)))
            if (i + 1) % len(OPS) != j
        }
        self.assertFalse(novel & familiar)

    def test_all_saved_models_load(self):
        for path in ROOT.glob("*.pt"):
            model, alpha = load(path)
            s = Session(model, alpha)
            s.feed("У Ани гусь. ")
            self.assertEqual(len(s.generate(3, temp=0)), 3)

    def test_greedy_rollout(self):
        model, alpha = load(ROOT / "v14-balanced-17.pt")
        prompts = [group[0][0] for group in suite()]
        actual = list(rollout(model, alpha, prompts))
        for prompt, result in zip(prompts, actual, strict=True):
            session = Session(model, alpha)
            session.feed(prompt)
            self.assertEqual(session.generate(len(result), temp=0), result)

    def test_capacity(self):
        params = sum(p.numel() for p in self.net.parameters())
        self.assertEqual(params, 276290)
        self.assertLess(params, 278168)

    @torch.no_grad()
    def test_no_future_information(self):
        x = self.inputs
        for n in (1, 3, 33, 96):
            torch.testing.assert_close(self.net(x[:, :n]), self.net(x)[:, :n], atol=1e-5, rtol=1e-4)

    @torch.no_grad()
    def test_chunks(self):
        x = self.inputs
        for links in (True, False):
            state = State()
            pieces = [
                self.net.scan(part, state, links) for part in torch.split(x, [4, 1, 13, 40, 43], 1)
            ]
            torch.testing.assert_close(
                torch.cat(pieces, dim=1), self.net(x, links), atol=1e-5, rtol=1e-4
            )
            self.assertEqual(tuple(state.address.shape), (3, KEY))
            self.assertEqual(tuple(state.table.shape), (3, KEY, MEM))

    def test_session_and_trace(self):
        plain = Session(self.net, self.alpha)
        traced = Session(self.net, self.alpha)
        parts = ["У Ани гусь. " * 15, "x    =    7\n", "print(x)\n"]
        trace = []
        for part in parts:
            feed(traced, part, trace)
        plain.feed("".join(parts))
        self.assertEqual("".join(t["char"] for t in trace), "".join(parts))
        self.assertEqual(trace[0]["delta_norm"], 0.0)
        x = torch.tensor([self.alpha.encode("".join(parts))])
        torch.testing.assert_close(self.net(x)[0, -1], traced.logits, atol=1e-5, rtol=1e-4)
        self.assertEqual(plain.generate(7, temp=0), traced.generate(7, temp=0))
        self.assertEqual(len(fields(plain.state)), 4)
        self.assertEqual(sum(v.numel() for v in vars(plain.state).values()), 2 * 128 + KEY * (MEM + 1))

    @torch.no_grad()
    def test_memory_has_causal_effect(self):
        state = State()
        x = self.inputs
        self.net.scan(x[:, :40], state)
        erased = State(state.first, state.second, state.address, torch.zeros_like(state.table))
        intact = self.net.scan(x[:, 40:41], state)
        no_memory = self.net.scan(x[:, 40:41], erased)
        self.assertGreater((intact - no_memory).abs().max().item(), 1e-5)

    def test_gradient_on_switch_read_and_write(self):
        self.net.zero_grad(set_to_none=True)
        self.net(self.inputs[:, :12])[:, -1].square().mean().backward()
        for grad in [
            *self.net.gates.weight.grad,
            self.net.key.weight.grad,
            self.net.value.weight.grad,
            self.net.refine.weight.grad,
        ]:
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_held_out_examples(self):
        base = original_groups()["code_2"]
        cases = groups()
        self.assertTrue(all(split(g[0][0]) == "test" for g in base))
        for name, rows in cases.items():
            labeled(self.alpha, rows)
            if name.startswith("spaces_") or name in ("asymmetric", "uneven", "tabs"):
                for expected, actual in zip(base, rows, strict=True):
                    for (f, q, a), (f2, q2, a2) in zip(expected, actual, strict=True):
                        self.assertEqual((q, a), (q2, a2))
                        self.assertEqual("".join(f.split()), "".join(f2.split()))


if __name__ == "__main__":
    unittest.main()
