"""Fast checks of candidate-overlap and differential-probe accounting."""
import unittest

from .overlap import compare, train_index


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.body = "def solve(xs):\n    return max(xs)"
        self.train = {"a": {"code": self.body, "prompt": "take the largest"}}
        self.tasks = {"q": {"id": "q", "prompt": "largest or None",
                            "code": "def solve(xs):\n    return max(xs) if xs else None",
                            "cases": [{"args": [[3, 5]], "expected": 5}]}}
        self.probes = {"q": [{"args": [[]], "expected": None}]}
        self.index = train_index(self.train)

    def test_training_answer_can_pass_different_spec(self):
        generated = {"q": {"code": self.body + "\n"}}
        result = compare(self.tasks, generated, self.probes, self.index)
        self.assertEqual(result["passed"]["train_code"], 1)
        self.assertEqual(result["passed"]["train_prompt"], 0)
        self.assertEqual(result["passed"]["train_shape"], 1)
        self.assertEqual(result["passed"]["exact_reference"], 0)
        self.assertEqual(result["passed_extra"]["n"], 0)

    def test_rename_is_same_shape_not_exact(self):
        generated = {"q": {"code": self.body.replace("xs", "values")}}
        result = compare(self.tasks, generated, self.probes, self.index)
        self.assertEqual(result["passed"]["train_code"], 0)
        self.assertEqual(result["passed"]["train_shape"], 1)

    def test_new_shape_survives(self):
        result = compare(self.tasks, self.tasks, self.probes, self.index)
        self.assertEqual(result["passed_extra"]["outside_shape"], 1)
        self.assertEqual(result["passed_extra"]["exact_reference"], 1)
        self.assertEqual(result["passed"]["n"], 1)

    def test_mismatch_and_absent_probes(self):
        with self.assertRaises(ValueError):
            compare(self.tasks, {}, self.probes, self.index)
        with self.assertRaises(ValueError):
            compare(self.tasks, self.tasks, {"q": []}, self.index)


if __name__ == "__main__":
    unittest.main()
