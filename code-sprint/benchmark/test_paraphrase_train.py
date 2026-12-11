"""Control checks on all 4,096 training rows, without reading val/test prompts."""
from collections import Counter
import random
import re
import unittest

from .generate import FAMILIES, make_partition
from .paraphrase_train import STYLES, augment, check_row, choose_styles, parse_train_prompt, target_digest


class ReframeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(20261211)
        seen = set()
        cls.rows = [row for family in FAMILIES
                    for row in make_partition(rng, "train", family, "base", 2048, seen)]
        rng.shuffle(cls.rows)
        cls.rewritten, cls.choices = augment(cls.rows)

    def test_exact_target_alignment(self):
        self.assertEqual(len(self.rows), len(self.rewritten))
        self.assertEqual(target_digest(self.rows), target_digest(self.rewritten))
        for source, output in zip(self.rows, self.rewritten):
            self.assertEqual(source, dict(output, prompt=source["prompt"]))
            self.assertEqual(source["id"], output["id"])
            self.assertEqual(source["code"], output["code"])
            self.assertEqual(source["cases"], output["cases"])

    def test_all_prompts_preserve_instructions(self):
        for old, new in zip(self.rows, self.rewritten):
            request = parse_train_prompt(old["prompt"])
            actions = (*request.steps, request.output)
            text = new["prompt"].casefold()
            pos = 0
            for phrase in actions:
                pos = text.index(phrase.casefold(), pos) + len(phrase)
            self.assertEqual(re.findall(r"\d+", new["prompt"]), re.findall(r"\d+", old["prompt"]))
            self.assertIn(request.domain, new["prompt"])
            self.assertIn("solve(x)", new["prompt"].splitlines()[0])

    def test_balanced_deterministic_selection(self):
        self.assertEqual(self.choices, choose_styles(list(reversed(self.rows)), 814))
        for family in FAMILIES:
            frequencies = Counter(self.choices[r["id"]] for r in self.rows if r["family"] == family)
            self.assertEqual(frequencies["unchanged"], 819)
            self.assertEqual(sorted(frequencies[s] for s in STYLES), [307, 307, 307, 308])

    def test_prompt_generation_does_not_consult_answers(self):
        other = [dict(r, code="not provided", cases=[]) for r in self.rows]
        rewritten, _ = augment(other)
        self.assertEqual([x["prompt"] for x in rewritten], [x["prompt"] for x in self.rewritten])

    def test_refuse_non_training_and_invalid_rewrites(self):
        row = self.rows[0]
        with self.assertRaises(ValueError):
            augment([dict(row, split="val")])
        with self.assertRaises(ValueError):
            augment([row, row])
        with self.assertRaises(ValueError):
            check_row(row, dict(row, code="changed"), "unchanged")
        with self.assertRaises(ValueError):
            check_row(row, dict(row, prompt=row["prompt"] + " 42"), "labels")


if __name__ == "__main__":
    unittest.main()
