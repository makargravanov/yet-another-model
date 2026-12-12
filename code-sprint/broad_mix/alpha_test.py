"""Fixture-based alpha-conversion tests. No evaluation split, model or native candidate code."""
import hashlib
import json
import unittest

from benchmark.guard import prepare
from .alpha_local import equivalent, select_names, transform
from .alpha_prepare import SOURCE, SOURCE_SHA, convert, read_jsonl


def fixture(code, args, expected, spec="Compute the answer."):
    signature = code.partition("\n")[0].removeprefix("def ").removesuffix(":")
    return dict(id="fixture", split="train", entry_point="solve",
                prompt=f"Implement the Python function {signature}.\n{spec}",
                code=code, cases=[dict(args=args, expected=expected)])


class ScopeTests(unittest.TestCase):
    def test_loops_and_parameter_updates(self):
        row = fixture("""def solve(xs, start):
    start += 1
    total = start
    for value in xs:
        if value > 0:
            total += value
    return total""", [[1, -3, 5], 2], 9)
        out, reason, n = transform(row)
        self.assertEqual((reason, n), ("changed", 2))
        self.assertEqual(out["code"], """def solve(xs, start):
    start += 1
    v0 = start
    for v1 in xs:
        if v1 > 0:
            v0 += v1
    return v0""")
        self.assertEqual(dict(out, code=row["code"]), row)
        self.assertEqual(transform(out)[1], "existing_slot")

    def test_attributes_calls_and_comprehension(self):
        row = fixture("""def solve(words):
    chosen = [word.strip() for word in words if len(word) > 0]
    return chosen""", [[" A", "", "a "]], ["A", "a"])
        code = transform(row)[0]["code"]
        self.assertEqual(code, """def solve(words):
    v0 = [v1.strip() for v1 in words if len(v1) > 0]
    return v0""")

    def test_shadowing_and_ambiguous_scopes_are_identities(self):
        for code, args, expected, reason in [
                ("def solve(xs):\n    return [xs for xs in xs]", [[1, 2]], [1, 2], "shadowed_binding"),
                ("def solve(xs):\n    k = 1\n    return [k for k in xs]", [[3]], [3], "shadowed_binding"),
                ("def solve(xs):\n    return [x for x in xs] + [x for x in xs]",
                 [[2]], [2, 2], "shadowed_binding"),
                ("def solve(xs):\n    return [[x for x in group] for group in xs]",
                 [[[2]]], [[2]], "nested_comprehension"),
                ("def solve(x):\n    return [a for a in [x]] if x else a",
                 [1], [1], "outer_reference"),
                ("def solve(x):\n    key = x\n    return key if x else extra",
                 [1], 1, "unresolved_global"),
                ("def solve(x):\n    solve = x\n    return solve", [3], 3, "reserved_binding"),
                ("def solve(x):\n    map = x\n    return map", [3], 3, "reserved_binding"),
                ("def solve(x):\n    upper = x.upper()\n    return upper",
                 ["abc"], "ABC", "reserved_binding")]:
            with self.subTest(reason=reason):
                row = fixture(code, args, expected)
                self.assertEqual(transform(row), (row, reason, 0))

    def test_prose_constants_and_new_slot_collisions(self):
        row = fixture("def solve(x):\n    answer = x\n    return answer", [2], 2)
        self.assertEqual(transform(row), (row, "mentioned_name", 0))
        row = fixture("def solve(x):\n    tmp = x\n    return 'tmp'", [2], "tmp")
        self.assertEqual(transform(row), (row, "mentioned_name", 0))
        row = fixture("def solve(v0):\n    tmp = v0\n    return tmp", [2], 2, "Compute v1.")
        self.assertEqual(select_names(prepare(row["code"]), row["prompt"]), {"tmp": "v2"})

    def test_value_and_type_checks(self):
        row = fixture("def solve(x):\n    tmp = x\n    return tmp", [1], 2)
        self.assertEqual(transform(row), (row, "unverified", 0))
        left = prepare("def solve(): return [True]")
        right = prepare("def solve(): return [1]")
        self.assertFalse(equivalent(left, right, [{"args": [], "expected": [True]}]))
        self.assertFalse(equivalent(left, left, []))
        with self.assertRaises(ValueError):
            transform(dict(row, split="val"))


@unittest.skipUnless(SOURCE.exists(), "Local training corpus is optional")
class FrozenTrainTests(unittest.TestCase):
    def test_replay_and_output_pin(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), SOURCE_SHA)
        rows = list(read_jsonl(SOURCE).values())
        converted, ledger = convert(rows)
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in converted])
        self.assertEqual(sum(r["reason"] == "changed" for r in ledger), 667)
        self.assertFalse(any(r["reason"] == "unverified" for r in ledger))
        raw = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in converted).encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "4f49b7d940e2ae28e184ec70737c30b1ef2e3a4b9831731f08188df3bb286d29")


if __name__ == "__main__":
    unittest.main()
