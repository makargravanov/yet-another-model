"""Synthetic parity, leakage, cache, and routing checks; no external data required."""
import unittest

import torch

from architecture import recovery, train
from architecture.common import batch, encode_pair
from architecture.lex import BOS, EOS, PAD, Vocabulary
from architecture.models import parameter_count
from broad_mix.retrieval_prepare import NOTE
from .lanes import MARK, MARK_ID, PLAIN, SPLIT, MarkedVocabulary, build
from .run import engine_id, isolated


def same_init(width=32, vocab=320):
    torch.manual_seed(17)
    ordinary = build(PLAIN, vocab, width)
    torch.manual_seed(17)
    segmented = build(SPLIT, vocab, width)
    return ordinary, segmented


class LaneChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.base, self.segment = same_init()
        self.req = [BOS, 10, 11, 12, EOS]
        self.hint = self.req[:-1] + [MARK_ID, 18, 19, 20, EOS]
        self.target = torch.tensor([[BOS, 10, 11, 21, 22, 23, 24, 25, 26, 13, 30, 11]])
        self.mixed = torch.tensor([self.hint, self.req + [PAD]*4])

    def test_seed_and_no_hint_exact_replay(self):
        full, segmented = same_init(128, 1024)
        self.assertEqual(parameter_count(full),603366)
        self.assertEqual(parameter_count(full),parameter_count(segmented))
        for name,value in full.state_dict().items():
            self.assertTrue(torch.equal(value,segmented.state_dict()[name]))
        prompts = torch.tensor([self.req,[BOS, 9, EOS, PAD, PAD]])
        target = self.target.repeat(2,1)
        original = full(prompts,target)
        paired = segmented(prompts,target)
        self.assertTrue(torch.equal(original, paired))
        original.sum().backward()
        paired.sum().backward()
        for p,q in zip(full.parameters(),segmented.parameters()):
            self.assertTrue(torch.equal(p.grad,q.grad))

    def test_source_isolation_and_pooled_request(self):
        a,b = self.hint.copy(), self.hint.copy()
        b[-4:-1] = [64,65,66]
        tape = self.segment.encode(torch.tensor([a,b]))
        keys, values, valid, summary, addresses, request = tape
        n = len(self.req)
        self.assertEqual(request.sum().item(), 2*n)
        self.assertEqual(valid.sum().item(), 2*len(self.hint))
        self.assertTrue(torch.equal(summary[0],summary[1]))
        self.assertTrue(torch.equal(keys[0,:,:n],keys[1,:,:n]))
        self.assertTrue(torch.equal(values[0,:n],values[1,:n]))
        self.assertTrue(torch.equal(addresses[0,:,:n],addresses[1,:,:n]))
        self.assertFalse(torch.equal(values[0,n:],values[1,n:]))
        self.assertTrue(torch.allclose(summary[:1],self.base.encode(torch.tensor([self.req]))[3],
                                       atol=1e-6, rtol=1e-5))

    def test_first_read_isolated_but_second_sees_code(self):
        alt = self.hint.copy()
        alt[-2] += 5
        observed = []
        handles = [m.register_forward_pre_hook(lambda module,args:observed.append(args[0].detach()))
                   for m in self.segment.project_reads]
        try:
            self.segment(torch.tensor([self.hint,alt]),self.target.repeat(2,1))
        finally:
            for handle in handles:
                handle.remove()
        self.assertTrue(torch.equal(observed[0][0],observed[0][1]))
        self.assertFalse(torch.equal(observed[1][0],observed[1][1]))

    def test_hint_penalty_is_zero(self):
        tape = self.segment.encode(self.mixed)
        request = tape[-1]
        baseline = self.segment.decode(tape,self.target.repeat(2,1))[0]
        fake_hint_time = tape[4].masked_fill(~request,1e6)
        perturbed = self.segment.decode((*tape[:4],fake_hint_time,request),self.target.repeat(2,1))[0]
        self.assertTrue(torch.equal(baseline,perturbed))

    def test_cached_matches_whole_prefix_and_mixed_no_hint(self):
        tape = self.segment.encode(self.mixed)
        targets = self.target.repeat(2,1)
        logits = self.segment.decode(tape,targets)[0]
        state, steps = None, []
        for token in targets.split(1,dim=1):
            values,state = self.segment.decode(tape,token,state)
            steps.append(values)
        torch.testing.assert_close(torch.cat(steps,dim=1),logits,atol=3e-6,rtol=3e-5)
        torch.testing.assert_close(logits[1:],self.base(self.mixed[1:],self.target),atol=3e-6,rtol=3e-5)
        self.assertEqual([x.shape[1] for x in state], [8,8,1])

    def test_ambiguous_marker_rejected(self):
        values = torch.tensor([[BOS, MARK_ID, MARK_ID, EOS]])
        self.assertRaises(ValueError,self.segment.encode,values)
        v = MarkedVocabulary.fit(["abc"],symbols=8,arg_slots=4)
        for text in ["a"+NOTE+"b"+NOTE+"c", "a"+MARK+"b", "a"+NOTE]:
            self.assertRaises(ValueError,v.encode_source,text,v.bindings(text))

    def test_marker_and_bindings(self):
        request = "Implement the Python function solve(x).\nAdd 12."
        code = "def solve(x):\n    return x + 12"
        hint = "def solve(a):\n    return a + 41"
        texts = [request,code]*3
        v = MarkedVocabulary.fit(texts, symbols=8,arg_slots=4)
        base = Vocabulary.fit(texts,symbols=8,arg_slots=4)
        self.assertEqual(v.tokens,base.tokens)
        row = dict(prompt=request+NOTE+hint,code=code)
        source,target = encode_pair(v,row)
        _,expected = encode_pair(base,row)
        self.assertTrue(torch.equal(target, expected))
        self.assertEqual(source.tolist().count(MARK_ID),1)
        self.assertEqual(v.decode(source.tolist(),v.bindings(row["prompt"])),request+MARK+hint)
        for a,b in zip(encode_pair(v,dict(prompt=request,code=code)),
                       encode_pair(base,dict(prompt=request,code=code))):
            self.assertTrue(torch.equal(a,b))

    def test_training_overrides_local_only(self):
        before = recovery.engine_id()
        initial = train.build
        with isolated():
            self.assertIs(train.build,build)
            self.assertIsNot(train.Vocabulary, Vocabulary)
            self.assertNotEqual(before, recovery.engine_id())
            self.assertEqual(recovery.engine_id(),engine_id())
        self.assertIs(train.build,initial)
        self.assertEqual(before, recovery.engine_id())
        self.assertIs(train.Vocabulary,Vocabulary)


if __name__ == "__main__":
    unittest.main()

