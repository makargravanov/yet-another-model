import unittest

from broad_edit_action.actions import apply,build_action


class Action(unittest.TestCase):
    def test_exact_single_site_and_abstention(self):
        src="def solve(x):\n    return x >= 3\n\n# Make >= strict."
        patch=build_action(">=",">")
        self.assertIn("return x > 3",apply(src,patch))
        self.assertFalse(apply(src,"PATCH >= TO ;"))
        self.assertFalse(apply(src,"PATCH > TO >="))
        repeated="def solve(x):\n    return x >= 0 and x >= 3\n\n# Make some boundary strict."
        self.assertFalse(apply(repeated,patch))


if __name__=="__main__":
    unittest.main()
