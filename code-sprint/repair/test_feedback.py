import unittest

from repair.feedback import derive


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.row=dict(id="demo",entry_point="solve",prompt="Write solve(x) to add two.",
                      cases=[{"args":[4],"expected":6},{"args":[83],"expected":85},
                             {"args":[-2],"expected":0}],
                      code="def solve(x):\n    return x+2\n",
                      buggy="def solve(x):\n    return x+1\n")

    def test_only_public_examples_enter_prompt(self):
        tasks,fixes,retain=derive([self.row],None,1,True)
        self.assertEqual(len(fixes),1)
        self.assertFalse(retain)
        self.assertIn("returned 5",fixes[0]["feedback"])
        self.assertEqual(tasks[0]["cases"],self.row["cases"][1:])
        self.assertNotIn("83",fixes[0]["prompt"])
        self.assertNotIn("85",fixes[0]["prompt"])

    def test_public_pass_does_not_consult_private_cases(self):
        candidate="def solve(x):\n    return 6\n"
        tasks,fixes,retain=derive([self.row],{"demo":candidate},1,False)
        self.assertEqual(len(tasks),1)
        self.assertFalse(fixes)
        self.assertEqual(retain,[dict(id="demo",code=candidate)])

if __name__=="__main__":
    unittest.main()
