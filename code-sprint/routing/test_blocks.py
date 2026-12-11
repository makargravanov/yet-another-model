import unittest
import torch

from routing.block_memory import BlockMemory, block_tape, read


class BlocksTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(74)
        torch.set_num_threads(1)

    def test_all_blocks_match_dense_including_padding(self):
        query,keys,values=torch.rand(2,5,8),torch.rand(2,9,8),torch.rand(2,9,8)
        valid=torch.tensor([[True]*9,[True]*5+[False]*4])
        out,trace=read(query,block_tape(keys,values,valid,4),9,coarse_weight=0)
        weights=((query@keys.transpose(1,2))*8**-0.5).masked_fill(~valid[:,None,:],-torch.inf)
        torch.testing.assert_close(out,weights.softmax(-1)@values)
        torch.testing.assert_close(trace.sum(dim=-1),torch.ones(2,5))

    def test_incremental_matches_batched_and_backpropagates_finite(self):
        model=BlockMemory(32,width=24,block_size=4,top_blocks=1).eval()
        prompt=torch.tensor([[2,7,5,8,2,3,7],[3,4,6,0,0,0,0]])
        prefix=torch.tensor([[1,4,5,2],[1,8,6,3]])
        tape=model.encode(prompt)
        full,_=model.decode(tape,prefix)
        state=None
        parts=[]
        for token in prefix.split(1,1):
            decoded,state=model.decode(tape,token,state)
            parts.append(decoded)
        torch.testing.assert_close(full,torch.cat(parts,dim=1),rtol=1e-4,atol=2e-6)
        full.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__=="__main__":
    unittest.main()
