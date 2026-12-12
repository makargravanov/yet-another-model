import unittest

from broad_mix.retrieval_prepare import Index,append


def r(uid,description,group,params="n"):
    return dict(id=uid,code=f"def solve({params}):\n    return 0",
                prompt=f"Implement the Python function solve({params}).\n{description}",
                cases=[], group_sha256=group)


class RetrievalIndex(unittest.TestCase):
    def test_self_groups_arity_and_original_target_excluded(self):
        rows=[r("same_group","Count zeros in the list","A"),
              r("far","Count ones in a sequence","B"),
              r("closest","Count zeros in a sequence","C"),
              r("wrong_arity","Count zeros in the list","D","n, k")]
        index=Index(rows)
        query=r("same_group","Count zeros in the list","A")
        hit=index.nearest(query,forbid_group=True)
        self.assertEqual(hit["id"],"closest")
        new=append(query,hit)
        self.assertEqual(new["cases"],query["cases"])
        self.assertEqual(new["code"],query["code"])
        self.assertTrue(new["prompt"].startswith(query["prompt"]))


if __name__=="__main__":
    unittest.main()
