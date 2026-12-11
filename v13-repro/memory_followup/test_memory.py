import unittest

import torch

from run import MODES, CHARS, WordMemory, correct, encode, links, make_examples, swapped
from check_free import generate


class MemoryTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(100)
        self.model = WordMemory(len(CHARS)).eval()

    def test_strictly_earlier_word(self):
        sample = "a=3 b a?"
        self.assertEqual(links(sample)[-1], [2, 4, 6, 0])
        self.assertEqual(links("a a a ")[-1], [4, 0, 0, 0])
        self.assertEqual(links("a abc ")[-1], [0, 0, 0, 0])

    def test_prefix(self):
        # Altering or withholding any future input cannot change prior links.
        for _, p, a in make_examples(77, "val", 16):
            text = p + a
            full = links(text)
            for i in range(len(text)):
                self.assertEqual(links(text[:i]), full[:i])
        x, edges, _ = encode(make_examples(77, "val", 16))
        with torch.no_grad():
            for mode in MODES:
                full = self.model(x, edges, mode)
                for i in (1, 21, 40, 62):
                    torch.testing.assert_close(full[:, :i], self.model(x[:, :i], edges[:, :i], mode))

    def test_generation(self):
        records = make_examples(88, "test", 24)
        self.assertEqual(swapped(swapped(records)), records)
        for mode in MODES:
            outputs, ended = generate(self.model, mode, [p for _, p, _ in records], 6)
            free = [done and answer == row[2] for answer, done, row in zip(outputs, ended, records)]
            self.assertEqual(free, correct(self.model, mode, encode(records)))


if __name__ == "__main__":
    unittest.main()
