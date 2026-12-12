"""Test non-mutating proposal input and output formatting."""
import unittest

from benchmark.guard import Rejected
from broad_edit_action.suggest import proposed_diff,request_prompt


class SuggestTests(unittest.TestCase):
    def test_request_is_flattened_to_one_comment(self):
        src="def solve(x):\n    return abs(x)\n"
        self.assertEqual(request_prompt(src,"Make it\nstrict."),
                         src+"\n# Make it strict. Return the full function.")

    def test_disallowed_program_is_rejected(self):
        with self.assertRaises(Rejected):
            request_prompt("import math\ndef solve(x): return x\n","Modify the return")

    def test_unified_diff_without_editing_source(self):
        src="def solve(x):\n    return x >= 5\n"
        self.assertIn("+    return x > 5",proposed_diff(src,src.replace(">=",">"),"probe.py"))
        self.assertIn(">=",src)


if __name__=="__main__":
    unittest.main()
