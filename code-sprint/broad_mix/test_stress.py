import unittest

from benchmark.evaluate import evaluate
from broad_mix.stress import add_cases,key


class DifferentialCases(unittest.TestCase):
    def test_new_unique_cases_follow_reference(self):
        row={"id":"divide","prompt":"Describe divide.","entry_point":"solve",
             "code":"def solve(x, y): return x // y",
             "cases":[{"args":[8,1],"expected":8},{"args":[6,2],"expected":3}]}
        probes=add_cases(row)
        k={key(r["args"]) for r in probes}
        self.assertEqual(len(k),len(probes))
        self.assertTrue(k)
        self.assertNotIn(key([8,1]),k)
        self.assertFalse(any(c["args"][1]==0 for c in probes))
        self.assertTrue(evaluate(row["code"],probes)["passed"])
        self.assertEqual(probes,add_cases(row))


if __name__=="__main__":
    unittest.main()
