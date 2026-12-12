"""Small offline checks; no external corpus or checkpoint required."""
import json
import unittest
from unittest.mock import patch

import torch

from natural_mix.retrieval import retrieval
from .features import Code, Prompt, FEATURES, lexical
from .index import TRAIN_SHA, Index, public
from .mine import labels
from .model import Encoder, comparisons, pack
from .predict import prompts
from .score import audit, tally
from .selector import Selector, pick
from .train import pair_tensors


def example(uid, description="Increase by one", expr="x + 1", params="x", split="train"):
    return dict(id=uid, prompt=f"Implement the Python function solve({params}).\n{description}",
                code=f"def solve({params}):\n    return {expr}", split=split,
                cases=[dict(args=[2], expected=3)])


class Retrieval(unittest.TestCase):
    def setUp(self):
        rows = [example("z"), example("a", expr="1 + x"), example("m", "Square", "x*x"),
                example("two", expr="x+y", params="x,y")]
        self.rows = {r["id"]:r for r in rows}
        self.query = self.rows["z"]
        self.train = public(self.rows)

    def test_reference_order_and_identity_exclusion(self):
        expected = retrieval(list(self.rows.values()), [self.query])["z"]
        index = Index(self.train)
        found = index.top(self.query["prompt"])
        self.assertEqual([(c["tfidf"], c["id"]) for c in found],
                         [(s, uid) for s, uid, _ in expected])
        self.assertEqual([c["id"] for c in found], ["a", "z", "m"])
        self.assertEqual(index.top(self.query["prompt"], exclude="z", k=1), found[:1])

    def test_off_diagonal_labels(self):
        candidates = [dict(id="a"), dict(id="m")]
        verdicts = labels(self.query, candidates, self.rows)["candidates"]
        self.assertEqual([(r["status"], r["label"]) for r in verdicts],
                         [("pass", 1), ("wrong", 0)])
        self.assertEqual({*self.train["m"]}, {"id","prompt","code"})

    def test_guard_rejections_not_negatives(self):
        outcomes = [dict(passed=True), dict(status="limit"), dict(status="rejected")]
        with patch("retrieval_rank.mine.evaluate", side_effect=outcomes):
            verdicts = labels(self.query, [dict(id="a"), dict(id="m")], self.rows)
        self.assertEqual([c["label"] for c in verdicts["candidates"]], [None, None])

    def test_exclude_self_wrong_reference_and_non_train(self):
        self.assertRaises(ValueError, labels, self.query, [dict(id="z")], self.rows)
        self.assertRaises(ValueError, labels, self.rows["m"], [], self.rows)
        self.assertRaises(ValueError, labels, example("v",split="val"), [], self.rows)
        bad = dict(self.rows, a=example("a",split="val"))
        self.assertRaises(ValueError, labels, self.query, [dict(id="a")], bad)

    def test_public_allowlist_and_strict_input(self):
        self.assertRaises(ValueError, Selector, self.rows, {})
        read = lambda rows:list(prompts(map(json.dumps, rows)))
        row = dict(id="s", prompt=self.query["prompt"])
        self.assertEqual(read([row]), [("s", row["prompt"])])
        self.assertRaises(ValueError, read, [self.query])
        self.assertRaises(ValueError, read, [row,row])

    def test_collision_precheck(self):
        alias = example("v", "New words", "a + 1", "a", "val")
        self.assertRaisesRegex(ValueError, "implementation overlap", audit, self.rows, {"v":alias})
        same = example("v", "INCREASE BY ONE!", "x - 1", split="val")
        self.assertRaisesRegex(ValueError, "prompt overlap", audit, self.rows, {"v":same})
        self.assertRaisesRegex(ValueError, "IDs", audit, self.rows, {"a":same})

    def test_inference_copies_one_unmodified_program_or_empty(self):
        model = Encoder(1,1,3)
        payload = dict(train_sha256=TRAIN_SHA, state=model.state_dict(), qv={}, kv={},
                       config=dict(q_size=1, k_size=1, width=3),
                       text_weights=torch.zeros(len(FEATURES)),
                       rank_weights=torch.zeros(len(FEATURES)+1))
        selector = Selector(self.train, payload)
        self.assertEqual(selector.choose(self.query["prompt"]), self.rows["a"]["code"])
        self.assertEqual(selector.choose(example("no", params="x,y,z")["prompt"]), "")


class Ranking(unittest.TestCase):
    def test_ast_positions_and_names(self):
        def features(params, expr):
            return Code(example("t", expr=expr, params=params)["code"]).features
        self.assertEqual(features("a,b", "a - b"), features("y,z", "y-z"))
        self.assertNotEqual(features("a,b", "a - b"), features("a,b", "b-a"))
        self.assertNotEqual(features("a,b", "a - b"), features("a,b", "a+b"))

    def test_feature_dimension(self):
        task = example("t")
        prompt = Prompt(task["prompt"])
        features = lexical(prompt, prompt, Code(task["code"]), dict(word=1, char=1))
        self.assertEqual(len(features), len(FEATURES))
        self.assertEqual(features[FEATURES.index("name_exact")], 1)
        self.assertRaises(ValueError, Prompt, "omitted signature")

    def test_each_query_has_equal_weight(self):
        targets = torch.tensor([[1, 0, 0, -1], [1, 1, 0, 0], [1, 1, -1, -1]])
        q, good, bad, weights = comparisons(targets)
        self.assertTrue((targets[q, good] == 1).all())
        self.assertTrue((targets[q, bad] == 0).all())
        self.assertEqual(q.tolist(), [0,0,1,1,1,1])
        self.assertEqual(weights[q==0].sum().item(), 0.5)
        self.assertEqual(weights[q==1].sum().item(), 0.5)
        self.assertRaises(ValueError, comparisons, targets[2:])

    def test_unverified_negative_cannot_be_cached(self):
        fake = dict(a=dict(candidates=[dict(id="b", label=0, status="limit")]), b={})
        self.assertRaisesRegex(ValueError, "Unverified negative", pair_tensors, fake, fake, [], [])

    def test_oov_bags_are_finite(self):
        model = Encoder(2,2,6).eval()
        out = model.vectors(model.prompt, pack([{}, {"other":2}, {"seen":1}], {"seen":1}))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue((out[:2] == 0).all())
        self.assertAlmostEqual(out[2].norm().item(), 1, places=5)

    def test_stable_argmax_and_short_pool(self):
        scores = [dict(score=s) for s in (2,2,3)]
        self.assertEqual(pick(scores, "score", 2), 0)
        self.assertEqual(pick(scores, "score", 10), 2)
        self.assertIsNone(pick([], "score", 10))

    def test_gains_losses_and_missing(self):
        rows = [dict(indices={"r":1}, pass_flags=list(pair), names=[True,False])
                for pair in ((True,False),(False,True),(True,True))]
        rows.append(dict(indices={"r":None}, pass_flags=[], names=[]))
        score = tally(rows, "r")
        self.assertEqual([score[k] for k in ("passed","gained","lost","both","changed")], [2,1,1,1,3])
        self.assertEqual(score["passing_and_names_match"], 0)


if __name__ == "__main__":
    unittest.main()

