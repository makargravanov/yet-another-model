import unittest

from broad_mix.retrieval_effect import study
from broad_mix.retrieval_prepare import NOTE


class RetrievalAnalysis(unittest.TestCase):
    def test_bad_hint_rescue_is_not_copy(self):
        old="def solve(n): return 1"
        good="def solve(n): return n"
        task=dict(prompt="Return the input.",split="val",cases=[dict(args=[2],expected=2)])
        src=dict(code=old,split="train")
        result=study({"q":task},{"t":src},
                     {"q":dict(prompt=task["prompt"]+NOTE+old,retrieved_id="t")},
                     {"q":dict(code=good)},{"q":dict(code=old)})
        self.assertEqual(result["copy_passed"],0)
        self.assertEqual(result["guided_passed"],1)
        self.assertEqual(result["unprompted_passed"],0)
        self.assertEqual(result["guided_only_with_bad_hint"],1)
        self.assertEqual(result["guided_same_ast_with_hint"],0)


if __name__=="__main__":
    unittest.main()
