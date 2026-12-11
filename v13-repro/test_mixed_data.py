"""Contract checks for the mixed text benchmark; never execute Python text."""
import re
import unittest

from mixed_data import ALPHABET, make_examples


def read_example(kind, prompt):
    context, question = prompt.removesuffix("\nОтвет: ").rsplit("Что ", 1)
    if kind == "qa":
        names = re.findall(r"\b[А-Я][а-я]{3}\b", context)
        items = re.findall(r"\b[а-я]{3}\b", context)
        return dict(zip(names, items, strict=True)), question.split()[-1].rstrip("?")
    values = {}
    for line in context.splitlines():
        key, value = line.split(" = ")
        values[key] = value if value.isdigit() else values[value]
    return values, re.fullmatch(r"выведет print\(([a-p])\)\?", question)[1]


class MixedTest(unittest.TestCase):
    def test_splits_and_labels(self):
        seen_pairs = set()
        for split, expected in (("train", 88), ("val", 16), ("test", 16)):
            rows = make_examples(17, split, 8192)
            self.assertEqual(len(set(rows)), len(rows))
            pairs = set()
            for i, (kind, prompt, answer) in enumerate(rows):
                self.assertEqual(kind, ("qa", "python")[i % 2])
                self.assertLessEqual(len(prompt + answer), 128)
                self.assertTrue(set(prompt + answer) <= set(ALPHABET))
                facts, key = read_example(kind, prompt)
                self.assertEqual(answer, facts[key])
                pairs.add(frozenset(facts))
                if i % 4 < 2:
                    _, paired, other = rows[i + 2]
                    self.assertEqual(prompt.rsplit("Что ", 1)[0], paired.rsplit("Что ", 1)[0])
                    self.assertNotEqual(answer, other)
            self.assertEqual(len(pairs), 2 * expected)
            self.assertTrue(pairs.isdisjoint(seen_pairs))
            seen_pairs.update(pairs)

    def test_seed_and_count(self):
        for n in range(9):
            rows = make_examples(17, "train", n)
            self.assertEqual(rows, make_examples(17, "train", n))
            self.assertEqual(len(rows), n)
        with self.assertRaises(ValueError):
            make_examples(17, "test", 23041)


if __name__ == "__main__":
    unittest.main()
