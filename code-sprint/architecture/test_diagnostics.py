"""Small paired-control checks, independent of stored runs."""
from collections import Counter
import unittest
from unittest.mock import Mock

from .common import encode_prompt
from .lex import Vocabulary
from .match_cpu import select
from .paired import cross_seed
from .mixed_report import settings
from .slot_probe import ShiftSlots
from .stencil_compare import budget_point
from .repair_probe import pairs, summarize, variants


class DiagnosticsTests(unittest.TestCase):
    def test_latest_checkpoint_within_lower_budget(self):
        left = [(1.2, "step-a"), (1.7, "step-b"), (2.1, "step-c")]
        right = [(1.1, "best"), (2.0, "last")]
        budget, used = select(left, right)
        self.assertEqual((budget, used), (2.0, [left[1], right[1]]))
        with self.assertRaises(ValueError):
            select(left, right, cap=0.1)

    def test_counterfactuals_preserve_only_visible_numerals(self):
        text = ("Add 30, then subtract 5.\nFix this.\n"
                "def f(x):\n    x = x + 31\n    x = x - 5\n    return x\n")
        vocab = Vocabulary.fit([text, text], symbols=8)
        native = vocab.bindings(text)
        original = encode_prompt(vocab, text, native)
        options, changed = variants(vocab, text)
        self.assertTrue(changed)
        for key in ("request_pinned", "blank_pinned"):
            _, slot_map = options[key]
            self.assertNotIn("31", slot_map)
            self.assertEqual(slot_map["30"], native["30"])
        self.assertEqual(options["blank_pinned"][0].numel(), original.numel())
        revised, slot_map = options["reverse_pinned"]
        self.assertEqual(Counter(revised.tolist()), Counter(original.tolist()))
        self.assertEqual(slot_map, native)
        self.assertNotEqual(vocab.decode(revised.tolist(), slot_map), text)

    def test_wins_require_the_same_id_in_both_seeds(self):
        scores = {(17, "dual"): {"a", "b", "c"}, (83, "dual"): {"b", "c"},
                  (17, "rotary"): {"b", "d"}, (83, "rotary"): {"a", "d"},
                  (17, "rclock"): {"a", "b", "c", "d"}, (83, "rclock"): {"b", "c", "d"}}
        summary = cross_seed({"a", "b", "c", "d"}, scores)
        self.assertEqual(summary["rotary"]["dual_wins_same_ids_both_seeds"], 1)
        self.assertEqual(summary["rotary"]["baseline_wins_same_ids_both_seeds"], 1)
        self.assertEqual(summary["rclock"]["dual_wins_same_ids_both_seeds"], 0)
        self.assertEqual(summary["rclock"]["by_seed"]["83"]["both"], 2)

    def test_slot_relabeling_changes_ids_not_spelling(self):
        text = "Summarize 33 4 805 6 77 13 55 42 17 33"
        native = Vocabulary.fit([text] * 2, symbols=8)
        altered = ShiftSlots(native.tokens, native.symbols)
        first = native.bindings(text)
        second = altered.bindings(text)
        self.assertEqual(set(first.values()), set(second.values()))
        self.assertTrue(all(first[n] != second[n] for n in second))
        self.assertEqual(altered.decode(altered.encode(text, second), second), text)
        self.assertFalse(altered.bindings("No numbers."))

    def test_closest_is_not_the_same_as_a_strict_cap(self):
        points = [dict(step=i, train_cpu_sec=t) for i, t in enumerate([100, 200, 300])]
        self.assertEqual(budget_point(points, 150, False), points[0])
        self.assertEqual(budget_point(points, 170, False), points[1])
        self.assertEqual(budget_point(points, 170, True), points[0])
        self.assertIsNone(budget_point(points, 70, True))

    def test_optional_arg_control_is_a_distinct_training_setting(self):
        def config(value):
            path = Mock()
            path.read_text.return_value = value
            run = Mock()
            run.__truediv__ = Mock(return_value=path)
            return settings(run)
        self.assertEqual(config('{}'), config('{"arg_slots":0,"arg_control":false}'))
        self.assertNotEqual(config('{"arg_slots":4}'), config('{"arg_slots":4,"arg_control":true}'))

    def test_paired_cases_must_agree(self):
        tasks = {
            "synthesis/1": dict(suite="synthesis", prompt="X", cases=[{}], code="c", entry_point="f"),
            "repair/repair/1": dict(suite="repair", prompt="X\n...", cases=[{}], code="c", entry_point="f"),
        }
        self.assertEqual(list(pairs(tasks)), [("repair/repair/1", "synthesis/1")])
        tasks["synthesis/1"]["cases"] = []
        with self.assertRaises(ValueError):
            list(pairs(tasks))

    def test_byte_identity_not_behavioral_equivalence(self):
        records = [dict(outputs=dict(original=dict(code="x", passed=True),
                                     alt=dict(code="x ", passed=True)))]
        result = summarize(records, "alt")
        self.assertEqual(result["identical"], 0)
        self.assertEqual(result["both_pass"], 1)


if __name__ == "__main__":
    unittest.main()
