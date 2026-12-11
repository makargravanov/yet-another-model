import unittest
import torch
from models import build, predict


class CausalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(177)
        torch.set_num_threads(1)
        self.x = torch.tensor([[2, 4, 3, 2, 4, 9, 8, 2, 2],
                               [5, 2, 5, 2, 2, 4, 5, 6, 8]])

    def test_future_suffix_cannot_change_prefix(self):
        for kind in ("graph", "gru", "transformer"):
            with self.subTest(kind=kind):
                model = build(kind, 10).eval()
                with torch.no_grad():
                    before = predict(model, kind, self.x)[:, :5]
                    other = torch.cat((self.x[:, :5], torch.zeros_like(self.x[:, 5:])), dim=1)
                    after = predict(model, kind, other)[:, :5]
                torch.testing.assert_close(before, after)

    def test_streaming_matches_full_input_with_repeated_chars(self):
        model = build("graph", 10).eval()
        with torch.no_grad():
            full = model(self.x)
            for size in (1, 2, 4, 9):
                state, chunks = None, []
                for chunk in self.x.split(size, dim=1):
                    result, state = model(chunk, state, carry=True)
                    chunks.append(result)
                torch.testing.assert_close(full, torch.cat(chunks, 1))

    def test_repeat_edges_change_output(self):
        model = build("graph", 10).eval()
        with torch.no_grad():
            full = model(self.x)
            no_edges = model(self.x, edges=False)
            self.assertGreater((full - no_edges).abs().max().item(), 1e-4)
            self.assertLess((full[:, 0] - no_edges[:, 0]).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
