import unittest

from natural_mix.rename_challenge import fidelity, renamed


class RenameChallenge(unittest.TestCase):
    def test_change_only_unreferenced_formals(self):
        row={"id":"x","split":"val","prompt":"Implement solve(val). Return the length.",
             "entry_point":"solve","cases":[{"args":[[0]],"expected":1}]}
        change=renamed(row)
        name,=change["formals"]
        self.assertEqual(change["prompt"],f"Implement solve({name}). Return the length.")
        self.assertEqual(change["cases"],row["cases"])
        self.assertTrue(fidelity(f"def solve({name}): return len({name})",[name]))
        self.assertFalse(fidelity("def solve(x): return len(x)",[name]))
        row["prompt"]="Implement solve(val). Return val."
        self.assertIsNone(renamed(row))


if __name__=="__main__":
    unittest.main()
