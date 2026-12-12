"""Gate initialization, intervention parity and causal cache tests."""
import unittest

import torch

from . import models, stencil_gate as gate


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_cold_start_and_first_endpoint(self):
        torch.manual_seed(83)
        base = models.build("stencil", 413, 96)
        rng = torch.get_rng_state()
        torch.manual_seed(83)
        model = gate.build(gate.MODEL, 413, 96)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(models.parameter_count(model), 306415)
        self.assertEqual(models.parameter_count(model) - models.parameter_count(base), 97)
        for key, tensor in base.state_dict().items():
            self.assertTrue(torch.equal(tensor, model.state_dict()[key]), key)
        x, y = torch.randint(3, 413, (3, 80)), torch.randint(3, 413, (3, 45))
        x[0, 25:] = 0
        model.force = 0
        self.assertTrue(torch.equal(base(x, y), model(x, y)))
        model.force = None
        model.observe = []
        result = model(x, y)
        self.assertTrue(torch.all(torch.cat(model.observe) == 0.5))
        result.square().mean().backward()
        self.assertGreater(model.weight.grad.abs().max().item(), 0)
        self.assertGreater(model.bias.grad.abs().max().item(), 0)

    @torch.inference_mode()
    def test_inference_parity(self):
        torch.manual_seed(17)
        model = gate.build(gate.MODEL, 413, 96).eval()
        model.weight.normal_()
        prompts = torch.randint(3, 413, (2, 62))
        prompts[0, 31:] = 0
        tokens = torch.randint(3, 413, (2, 36))
        for mode in (None, 0, 1):
            model.force = mode
            expected = model(prompts, tokens)
            torch.testing.assert_close(expected[:1], model(prompts[:1, :31], tokens[:1]),
                                       atol=1e-5, rtol=1e-5)
            altered = tokens.clone()
            altered[:, 23:] = 3
            torch.testing.assert_close(expected[:, :23], model(prompts, altered)[:, :23])
            state, tape, chunks = None, model.encode(prompts), []
            for t in tokens.split(1, dim=1):
                output, state = model.decode(tape, t, state)
                chunks.append(output)
            self.assertEqual([x.size(1) for x in state], [8, 8, 1])
            torch.testing.assert_close(expected, torch.cat(chunks, 1), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()

