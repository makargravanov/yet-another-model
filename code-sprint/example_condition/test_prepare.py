import unittest

from example_condition.prepare import expose


class Visibility(unittest.TestCase):
    def test_examples_are_disjoint_from_guard_probes(self):
        row={"id":"stable","prompt":"Return the sole value.","cases":[
             {"args":[i],"expected":i} for i in range(10)]}
        shown,control=expose(row)
        self.assertEqual(len(shown["public_cases"]),2)
        self.assertEqual(shown["cases"],control["cases"])
        self.assertEqual(len(shown["cases"]),8)
        self.assertEqual(control["prompt"],row["prompt"])
        hidden={q["args"][0] for q in shown["cases"]}
        self.assertTrue(hidden.isdisjoint(p["args"][0] for p in shown["public_cases"]))
        self.assertEqual(shown,expose(row)[0])


if __name__=="__main__":
    unittest.main()


class DuplicateProbes(unittest.TestCase):
    def test_removes_group_not_just_one_duplicate(self):
        from example_condition.disjoint import remove_duplicates
        old=[{"args":[1],"expected":1},{"args":[2],"expected":2},{"args":[1],"expected":1}]
        exposed={"q":{"split":"val","cases":old,"public_cases":[old[0]],"prompt":"show"}}
        orig={"q":{"split":"val","cases":old,"prompt":"bare"}}
        guide,clean,n=remove_duplicates(exposed,orig)
        self.assertEqual(n,2)
        self.assertEqual(guide[0]["cases"],[old[1]])
        self.assertEqual(clean[0]["cases"],guide[0]["cases"])
