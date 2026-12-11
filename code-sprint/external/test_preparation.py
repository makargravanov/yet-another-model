import ast
import unittest

from external.prepare_humaneval_slice import fixed_case
from external.prepare_repair import candidates, derive


class PreparationTests(unittest.TestCase):
    def test_statics_do_not_evaluate_assertion_rhs(self):
        def parse(s):
            return fixed_case(ast.parse(s, mode="eval").body)
        self.assertEqual(parse("candidate([5], -1) == 4"), {"args":[[5],-1],"expected":4})
        self.assertEqual(parse("not candidate(2)"), {"args":[2],"expected":False})
        self.assertIsNone(parse("candidate(5) == other(5)"))
        self.assertIsNone(parse("candidate(other(5)) == 1"))

    def test_operator_mutations_do_not_touch_ast_singletons(self):
        code = "def solve(x):\n    return x + x + 1\n"
        values = set(candidates(code, "tiny"))
        self.assertEqual(values, {
            "def solve(x):\n    return x - x + 1\n",
            "def solve(x):\n    return x + x - 1\n",
            "def solve(x):\n    return x + x + 2\n",
        })
        self.assertIn("x + x + 1", ast.unparse(ast.parse(code)))

    def test_test_cases_do_not_go_into_repair_prompt(self):
        row = dict(id="toy", family="math", split="test", prompt="Change a number.",
                   code="def solve(x):\n    return x + 1\n", cases=[{"args":[45398453],"expected":0}])
        def judge(code, cases, entry):
            return dict(passed=code == row["code"], n_passed=1)
        result, label = derive(row, judge, 300)
        self.assertEqual(label,"included")
        self.assertNotIn("45398453", result["prompt"])
        self.assertEqual(result["split"],"test")


if __name__ == "__main__":
    unittest.main()
