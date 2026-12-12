import random
import unittest
from unittest.mock import patch

import torch

from adaptive import MAX_READS, ROOT, V14, initialize, load

# isort: split
from generate import Session
from memory import State
from memory import load as load_old
from mixed import split

from dataset import chains, eval_sets
from predict import Reader


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(921)
        cls.x = torch.randint(1, 196, (4, 55))

    def test_original_and_new_control(self):
        ref, _ = load_old(V14 / "v14-balanced-17.pt")
        control, _ = initialize(17, "fixed")
        adaptive, _ = initialize(17, "adaptive")
        self.assertEqual(sum(p.numel() for p in adaptive.parameters()), 276390)
        self.assertEqual(sum(p.numel() for p in control.parameters()), 276290)
        for net in (control, adaptive):
            net.eval()
            torch.testing.assert_close(net(self.x), ref(self.x))

    def test_differentiable(self):
        net, _ = initialize(17, "adaptive")
        trace = {}
        pred = net.scan(self.x, State(), trace=trace)
        self.assertTrue(trace["expected"].requires_grad)
        self.assertTrue(torch.all((trace["expected"] >= 1) & (trace["expected"] <= MAX_READS)))
        pred.square().mean().backward()
        for p in [net.halt.weight, net.bias, net.key.weight, net.update.weight]:
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)

    @torch.no_grad()
    def test_true_early_exit(self):
        net, _ = initialize(17, "adaptive")
        net.eval()
        # Count the actual position updates, not just the controller's reported totals.
        for limit, offset, wanted in [(5, 100, 1), (3, -100, 3), (5, -100, 5), (1, 0, 1)]:
            net.limit, net.offset = limit, offset
            trace = {}
            with patch.object(net, "iterate", wraps=net.iterate) as spy:
                net.scan(self.x, State(), trace=trace)
                self.assertEqual(spy.call_count, wanted)
                self.assertEqual(int(trace["depth"].sum()), self.x.numel() * wanted)
                self.assertEqual(
                    sum(len(c.args[0]) for c in spy.call_args_list), self.x.numel() * wanted
                )

    @torch.no_grad()
    def test_selected_train_state_equals_early_exit(self):
        net, _ = initialize(17, "adaptive")
        net.halt.weight.normal_(0, 0.15)
        dense, early = {}, {}
        pred = net.scan(self.x, State(), trace=dense)
        net.eval()
        with patch.object(net, "iterate", wraps=net.iterate) as spy:
            batched = net.scan(self.x, State(), trace=early)
            executed = sum(len(c.args[0]) for c in spy.call_args_list)
            self.assertEqual(executed, int(early["depth"].sum()))
        self.assertGreater(len(early["depth"].unique()), 1)
        torch.testing.assert_close(dense["depth"], early["depth"])
        torch.testing.assert_close(pred, batched, atol=1e-5, rtol=1e-4)

    @torch.no_grad()
    def test_chunks_and_causality(self):
        net, _ = initialize(17, "adaptive")
        net.halt.weight.normal_(0, 0.13)
        net.eval()
        full = {}
        pred = net.scan(self.x, State(), trace=full)
        state = State()
        pos = 0
        for part in self.x.split([4, 23, 1, 27], 1):
            piece = {}
            result = net.scan(part, state, trace=piece)
            span = slice(pos, pos + part.shape[1])
            torch.testing.assert_close(result, pred[:, span], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(piece["depth"], full["depth"][:, span])
            pos += part.shape[1]
        self.assertEqual(sum(v.numel() for v in vars(state).values()), 4 * 1824)

    def test_identical_programs_different_queries(self):
        sets = eval_sets()
        for i in range(len(sets["ask_0"])):
            programs = [sets[f"ask_{hop}"][i] for hop in range(4)]
            self.assertEqual(len({f for rows in programs for f, _, _ in rows}), 1)
            self.assertEqual(len({q for rows in programs for _, q, _ in rows}), 8)
            for rows in programs:
                self.assertNotEqual(rows[0][-1], rows[1][-1])
                for facts, query, answer in rows:
                    self.assertEqual(split("".join(facts.splitlines(keepends=True)[:2])), "test")
                    values = {}
                    for line in facts.splitlines():
                        key, rhs = line.split(" = ")
                        values[key] = rhs if rhs.isdigit() else values[rhs]
                    self.assertEqual(values[query[6]] + "\n", answer)
        for rows in chains(random.Random(239), 128, "train"):
            facts = rows[0][0]
            self.assertIn(len(facts.splitlines()), (4, 6))
            self.assertEqual(split("".join(facts.splitlines(keepends=True)[:2])), "train")

    @torch.no_grad()
    def test_checkpoint_and_stream(self):
        for seed in (17, 83):
            net, alpha = load(ROOT / f"adaptive-{seed}.pt")
            reader = Reader(net, alpha)
            prompt = "n = 8\nk = 9\nx = n\ny = k\nprint(x)\n"
            reader.feed(prompt[:-9])
            reader.feed(prompt[-9:])
            session = Session(net, alpha)
            session.feed(prompt)
            info = {}
            logits = net.scan(torch.tensor([alpha.encode(prompt)]), State(), trace=info)
            torch.testing.assert_close(reader.logits, logits[0, -1], atol=1e-5, rtol=1e-4)
            self.assertEqual([row["reads"] for row in reader.trace], info["depth"][0].tolist())
            self.assertEqual(session.generate(2, temp=0), reader.generate(2, temp=0))


if __name__ == "__main__":
    unittest.main()
