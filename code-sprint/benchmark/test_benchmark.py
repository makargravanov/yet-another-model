"""Standard library checks: python -m unittest benchmark.test_benchmark."""
import ast
import unittest

from . import audit
from .evaluate import evaluate, individual, metrics
from .generate import generate
from .rich import audit as rich_audit
from .rich.__main__ import generate as rich_generate


def example(*args, expected):
    return {"args": list(args), "expected": expected}


def indexed(data):
    return {s: {row["id"]: row for row in rows} for s, rows in data.items()}


class GuardTests(unittest.TestCase):
    def test_equivalent_noncanonical_solution(self):
        cases = [example([-9, 3, 5], expected=[2, 4]), example([], expected=[])]
        self.assertTrue(evaluate("def adjust(nums):\n return [x-1 for x in nums if x>0]",
                                 cases, "adjust")["passed"])

    def test_negatives_short_circuit_and_slicing(self):
        source = "def solve(x):\n return (x // 3, x % 3, x and 12 // x, 'abc'[::-1])"
        cases = [example(-5, expected=(-2, 1, -3, "cba")), example(0, expected=(0, 0, 0, "cba"))]
        self.assertTrue(evaluate(source, cases)["passed"])

    def test_bounded_builtin_and_pure_methods(self):
        source = "def solve(s):\n return ' '.join(sorted(set(s.lower().strip().split())))"
        cases = [example("  Beta alpha aLPha  ", expected="alpha beta")]
        self.assertTrue(evaluate(source, cases)["passed"])

    def test_loop_early_return(self):
        source = ("def solve(xs):\n for x in xs:\n  if x < 0:\n   return -x\n"
                  " return 0")
        cases = [example([2, -3, -8], expected=3), example([], expected=0)]
        self.assertEqual(evaluate(source, cases)["n_passed"], 2)

    def test_strict_output_types(self):
        cases = [example(1, expected=[True]), example(0, expected=[0])]
        result = evaluate("def solve(x):\n return [x]", cases)
        self.assertEqual(result["status"], "wrong")
        self.assertEqual(result["n_passed"], 1)

    def test_outside_grammar(self):
        for source in (
            "import math\ndef solve(x): return x",
            "@cached\ndef solve(x): return x",
            "def solve(x, default=0): return x",
            "def solve(x):\n if False:\n  return unknown(x)\n return x",
            "def solve(x): return x.real",
            "def solve(x): return x.bit_length()",
            "def solve(x): return (lambda n: n)(x)",
            "def solve(x):\n while x:\n  x -= 1\n return x",
            "def solve(x):\n return x\ndef other(): return 1",
        ):
            with self.subTest(source=source):
                result = evaluate(source, [example(1, expected=1)])
                self.assertEqual(result["status"], "unsupported")

    def test_limits_and_runtime(self):
        for source in (
            "def solve(x): return 2 ** 100",
            "def solve(x): return [0] * 1000",
            "def solve(x): return list(range(129))",
            "def solve(x):\n for a in range(80):\n  for b in range(80):\n   pass\n return x",
            "def solve(x): return (x+1)" + " " * 2048,
        ):
            result = evaluate(source, [example(1, expected=1)])
            with self.subTest(source=source):
                self.assertIn(result["status"], ("rejected", "limit"))
        self.assertEqual(evaluate("def solve(x): return 1//x", [example(0, expected=0)])["status"], "runtime")
        self.assertEqual(evaluate("def solve(x):", [example(0, expected=0)])["status"], "syntax")
        with self.assertRaises(ValueError):
            evaluate("def solve(x): return x", [])

    def test_missing_and_unexpected_ids(self):
        task = {"id": "test", "code": "def solve(x): return x", "cases": [example(2, expected=2)]}
        scores = list(individual({"test": task}, {}))
        self.assertEqual(metrics(scores)["statuses"], {"missing": 1})
        self.assertEqual(metrics(scores)["pass_at_1"], 0)
        with self.assertRaises(ValueError):
            list(individual({"test": task}, {"wrong_id": task}))

    def test_interpreter_has_no_native_candidate_execution_calls(self):
        from . import guard
        from pathlib import Path
        tree = ast.parse(Path(guard.__file__).read_text(encoding="utf-8"))
        calls = {node.func.id for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        self.assertFalse({"eval", "exec", "compile"} & calls)


class PartitionTests(unittest.TestCase):
    def test_pipeline_generation_and_controls(self):
        data = generate(train_per_family=16, held_per_group=3)
        self.assertEqual(data, generate(train_per_family=16, held_per_group=3))
        report = audit.audit(indexed(data))
        self.assertEqual(report["val"]["tasks"], 24)
        self.assertEqual(report["test"]["passing"]["drop_first"], 0)
        for row in data["val"]:
            extra = audit.with_fresh_cases(row, 123, 32)
            self.assertTrue(evaluate(extra["code"], extra["cases"])["passed"])

    def test_loop_generation_and_controls(self):
        data = rich_generate(train_per_family=16, held_per_group=3)
        self.assertEqual(data, rich_generate(train_per_family=16, held_per_group=3))
        report = rich_audit.audit(indexed(data))
        self.assertEqual(report["val"]["tasks"], 18)
        self.assertEqual(report["test"]["passing"]["condition_forced_true"], 0)
        for row in data["val"]:
            extra = rich_audit.with_fresh_cases(row, 123, 32)
            self.assertTrue(evaluate(extra["code"], extra["cases"])["passed"])

    def test_cross_split_duplication_rejected(self):
        data = indexed(generate(train_per_family=4, held_per_group=1))
        uid, task = next(iter(data["train"].items()))
        data["test"][uid] = dict(task, split="test")
        with self.assertRaises(ValueError):
            audit.audit(data)


if __name__ == "__main__":
    unittest.main()
