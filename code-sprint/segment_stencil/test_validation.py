"""Audit helpers use only synthetic inputs."""
import unittest

import torch

from .validate import NOTE, cache_bytes, comparisons, public_retrieval_check


class EvaluationChecks(unittest.TestCase):
    def test_storage_views_count_once(self):
        x = torch.zeros(10)
        self.assertEqual(cache_bytes((x[:4],x[4:],x[-1:])),40)

    def test_compare_is_paired(self):
        labels = [(True,True,True,False),(False,False,False,True),
                  (False,False,True,True),(False,False,False,False)]
        keys = ("marked_clean","marked_hinted","segmented_clean","segmented_hinted")
        rows = [dict(id=i,**{k:dict(passed=v) for k,v in zip(keys,bits)})
                for i,bits in enumerate(labels)]
        result = comparisons(rows)
        self.assertEqual(result["hinted"],dict(n=4,before=1,after=2,gained=2,lost=1,both=0,neither=1))
        self.assertEqual(result["clean"]["gained"],1)
        self.assertEqual(result["segmented_add_hint"]["lost"],1)
        self.assertEqual(result["segmented_add_hint"]["gained"],1)

    def test_public_retrieval_rejects_non_top_hint(self):
        header = "Implement the Python function solve(x).\n"
        train = {"a":dict(prompt=header+"Double x",code="def solve(x): return x+x"),
                 "b":dict(prompt=header+"Halve x",code="def solve(x): return x/2")}
        clean = {"q":dict(prompt=header+"Double x")}
        def with_candidate(uid):
            return {"q":dict(prompt=clean["q"]["prompt"]+NOTE+train[uid]["code"],retrieved_id=uid)}
        self.assertEqual(public_retrieval_check(train,clean,with_candidate("a")),1)
        self.assertRaises(ValueError,public_retrieval_check,train,clean,with_candidate("b"))


if __name__ == "__main__":
    unittest.main()

