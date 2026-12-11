import unittest
from patch.prepare import convert


class PatchTests(unittest.TestCase):
    def test_instruction_does_not_repeat_functional_specification(self):
        row={"id":"example","split":"val","prompt":"Perform a grand transformation.",
             "code":"def solve(x):\n    x = x + 7\n    return x * 2\n",
             "buggy":"def solve(x):\n    x = x - 7\n    return x * 2\n","cases":[]}
        result=convert(row)
        self.assertNotIn("grand transformation",result["prompt"])
        self.assertIn("statement 1",result["prompt"])
        self.assertIn("operator - with +",result["prompt"])
        self.assertEqual(result["code"],row["code"])

    def test_ambiguous_match_is_dropped(self):
        row={"id":"extra","split":"train","prompt":"Add things.",
             "code":"def solve(x):\n    return x + 4 + 3\n",
             "buggy":"def solve(x):\n    return x + 3 + 3\n","cases":[]}
        self.assertIsNone(convert(row))


if __name__=="__main__":
    unittest.main()
