"""Invariant tests for the development-only editing dataset."""
from collections import defaultdict
import unittest

from benchmark.evaluate import evaluate, read_jsonl, same_value
from broad_mix.prepare import group_key
from .prepare import CACHE, candidates, Edit, positions, replace, rules, update_ast, prepare
from .score import tree
from .wording import literal_baseline, semantic_request


def source(body, probes):
    return {"id": "sample", "code": "def solve(x):\n    return " + body,
            "cases": [{"args": [x], "expected": y} for x, y in probes]}


class EditTests(unittest.TestCase):
    def test_literal_and_comparison(self):
        row = source("x < 2", [(1, True), (2, False), (3, False)])
        options = dict(candidates(row))
        self.assertIn(Edit("boundary", "<", "<="), options)
        self.assertIn(Edit("number", "2", "4"), options)
        self.assertEqual(options[Edit("boundary", "<", "<=")]["changed_cases"], 1)

    def test_unique_and_unsigned(self):
        self.assertFalse(list(candidates(source("x + 1 + 1", [(1, 3)]))))
        self.assertFalse(list(candidates(source("x + -1", [(1, 0)]))))
        # The text '0' inside a string literal is not a numeric site.
        self.assertFalse(list(candidates(source("x + '0'", [("t", "t0")]))))

    def test_silent_or_invalid_changes_rejected(self):
        row = source("x < 7", [(1, True), (3, True)])
        self.assertFalse(list(candidates(row)))
        row = source("x[0]", [([3], 3), ([2, 1], 2)])
        self.assertFalse(list(candidates(row)))

    def test_methods_and_builtins(self):
        for body, cases, edit in [
                ("x.upper()", [("abc", "ABC")], Edit("method", "upper", "lower")),
                ("min(x)", [([5, 1], 1)], Edit("builtin", "min", "max")),
                ("x == 'x'", [("x", True)], Edit("equality", "==", "!="))]:
            self.assertIn(edit, dict(candidates(source(body, cases))))

    def test_deterministic_editor_ignores_strings(self):
        code = "def solve(x):\n    return '1' if x > 1 else '0'"
        edit = literal_baseline(code + "\n# Change integer 1 to 3. Return the full function.")
        self.assertEqual(edit, code.replace("x > 1", "x > 3"))
        self.assertIsNone(literal_baseline(code + "\n# Make the > comparison inclusive."))

    def test_semantic_phrasings(self):
        for edit in rules():
            query = semantic_request(vars(edit))
            self.assertIn(edit.old, query)
            self.assertNotEqual(query, edit.request("Change {kind} {old} to {new}."))

    def test_value_types_matter_inside_lists(self):
        self.assertFalse(same_value([True], [1]))
        self.assertFalse(same_value([1.0], [1]))


@unittest.skipUnless((CACHE / "manifest.json").is_file(), "prepare the local corpus first")
class CorpusTests(unittest.TestCase):
    def test_data_contract(self):
        import ast
        seen_sources, seen_shapes = set(), set()
        allowed = set(rules())
        for part in ("train", "val"):
            by_source = defaultdict(list)
            shapes = set()
            tasks = read_jsonl(CACHE / (part + ".jsonl"))
            for row in tasks.values():
                self.assertEqual(row["split"], part)
                self.assertTrue(row["source"].startswith("oci/"))
                old, new = row["original"], row["code"]
                self.assertTrue(row["prompt"].startswith(old + "\n# "))
                self.assertEqual(len(row["cases"]), 10)
                edit = Edit(row["family"], row["old"], row["new"])
                self.assertIn(edit, allowed)
                sites = positions(old)[edit.old]
                self.assertEqual(len(sites), 1)
                self.assertEqual(replace(old, sites[0], edit), new)
                expected = prepare(old)
                self.assertTrue(update_ast(expected, edit))
                self.assertEqual(ast.dump(expected), tree(new))
                self.assertTrue(evaluate(new, row["cases"])["passed"])
                original = evaluate(old, row["cases"])
                self.assertEqual(original["status"], "wrong")
                self.assertEqual(original["n_passed"] + row["changed_cases"], 10)
                by_source[row["source"]].append(row)
                shapes.update((group_key(old), group_key(new)))
            for alternatives in by_source.values():
                self.assertLessEqual(len(alternatives), 2)
                if len(alternatives) == 2:
                    first, second = alternatives
                    self.assertEqual(first["original"], second["original"])
                    self.assertEqual([x["args"] for x in first["cases"]], [x["args"] for x in second["cases"]])
                    self.assertTrue(any(not same_value(a["expected"], b["expected"])
                                        for a, b in zip(first["cases"], second["cases"])))
            self.assertTrue(seen_sources.isdisjoint(by_source))
            self.assertTrue(seen_shapes.isdisjoint(shapes))
            seen_sources.update(by_source)
            seen_shapes.update(shapes)

    def test_paraphrases(self):
        regular, alternate = [read_jsonl(CACHE / (s + ".jsonl")) for s in ("val", "paraphrase")]
        self.assertEqual(regular.keys(), alternate.keys())
        for key, row in regular.items():
            first, second = row.copy(), alternate[key].copy()
            self.assertNotEqual(first.pop("prompt"), second.pop("prompt"))
            self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
