import unittest

from broad_mix.copy_edit import expand,learn_label


class CopyEdit(unittest.TestCase):
    def test_only_compatible_public_signature_and_working_train_reference_can_copy(self):
        row={"id":"q","prompt":"Implement solve(x). Keep value.","retrieved_id":"hit",
             "code":"def solve(x):\n return x","cases":[{"args":[4],"expected":4}]}
        idx={"hit":{"code":"def solve(x): return x+0"}}
        self.assertEqual(learn_label(row,idx)[0]["code"],"COPY\n")
        gen=dict(id="q",code="COPY")
        self.assertEqual(expand(gen,row,idx)[0]["code"],idx["hit"]["code"])
        self.assertEqual(expand(gen,dict(row,retrieved_id=None),idx)[0]["code"],"")
        self.assertFalse(learn_label(row,{"hit":{"code":"def solve(x): return x+1"}})[1])
        self.assertFalse(learn_label(row,{"hit":{"code":"def solve(y): return y"}})[1])

    def test_generated_python_passes_unchanged(self):
        p={"id":"a","code":"def solve(x): return x"}
        self.assertEqual(expand(p,{"prompt":"Implement solve(x). Return x."},{}),(p,False))


if __name__=="__main__":
    unittest.main()
