import unittest

import torch

from .models import build, parameter_count


class RecursiveControllerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.model = build("dual-recursive", 80, 48).eval()
        self.inputs = torch.randint(1, 80, (2, 24))
        self.prefix = torch.randint(1, 80, (2, 37))

    def test_parameter_budget(self):
        control = build("dual", 80, 48)
        self.assertLessEqual(abs(parameter_count(self.model) - parameter_count(control)), 48)

    @torch.no_grad()
    def test_streaming_and_chunk_boundaries(self):
        memory = self.model.encode(self.inputs)
        full, _ = self.model.decode(memory, self.prefix)
        for size in (1, 7, 16, 23):
            state = None
            logits = []
            for part in self.prefix.split(size, dim=1):
                output, state = self.model.decode(memory, part, state)
                logits.append(output)
            torch.testing.assert_close(torch.cat(logits, dim=1), full, atol=1e-5, rtol=1e-4)

    @torch.no_grad()
    def test_future_tokens_do_not_change_prefix(self):
        edited = self.prefix.clone()
        edited[:, 11:] = 7
        a = self.model(self.inputs, self.prefix)
        b = self.model(self.inputs, edited)
        torch.testing.assert_close(a[:, :11], b[:, :11], atol=1e-5, rtol=1e-4)
