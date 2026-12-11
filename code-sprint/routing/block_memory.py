"""Experimental coarse-to-fine reader: shortlist prompt blocks, read their tokens."""
import torch
from torch.nn import functional as F
from architecture.models import CursorMemory


def block_tape(keys, values, valid, size):
    """keys and values [B,S,D]; valid [B,S]. Return padded views and key centroids."""
    pad=(-keys.size(1))%size
    keys=F.pad(keys,(0,0,0,pad)).unflatten(1,(-1,size))
    values=F.pad(values,(0,0,0,pad)).unflatten(1,(-1,size))
    valid=F.pad(valid,(0,pad)).unflatten(1,(-1,size))
    centroid=(keys*valid.unsqueeze(-1)).sum(dim=2)/valid.sum(dim=2,keepdim=True).clamp_min(1)
    return keys,values,valid,centroid


def read(query,tape,k,coarse_weight=0.15,prior=None):
    """Coarse O(number of blocks), token attention only in shortlisted blocks."""
    keys, values, valid, centroid=tape
    scale=query.size(-1)**-0.5
    coarse=(query @ centroid.transpose(1,2))*scale
    if prior is not None:
        coarse=coarse+prior
    coarse=coarse.masked_fill(~valid.any(dim=-1)[:,None,:],-torch.inf)
    strength, select=coarse.topk(min(k,coarse.size(-1)),dim=-1)
    ar=torch.arange(query.size(0),device=query.device)[:,None,None]
    local_keys,local_values,local_mask=keys[ar,select],values[ar,select],valid[ar,select]
    scores=torch.einsum("btd,btkld->btkl",query,local_keys)*scale
    if coarse_weight:
        scores=scores+coarse_weight*strength.masked_fill(~torch.isfinite(strength),0).unsqueeze(-1)
    scores=scores.masked_fill(~local_mask,-torch.inf)
    probabilities=scores.flatten(2).softmax(-1).unflatten(2,scores.shape[2:])
    content=torch.einsum("btkl,btkld->btd",probabilities,local_values)
    trace=coarse.new_zeros(coarse.shape).scatter(2,select,probabilities.sum(dim=-1))
    return content,trace


class BlockMemory(CursorMemory):
    """Same trainable weights as dense CursorMemory; two routed reads per token."""
    def __init__(self,vocab,width=96,dropout=0.0,block_size=8,top_blocks=2):
        super().__init__(vocab,width,dropout)
        if min(block_size,top_blocks)<1:
            raise ValueError("positive block size and shortlist required")
        self.block_size=block_size
        self.top_blocks=top_blocks

    def encode(self,prompts):
        keys, values, valid, summary=super().encode(prompts)
        return block_tape(keys.transpose(1,2),values,valid[:,0,:],self.block_size),summary

    def decode(self,memory,prefixes,state=None):
        tape,summary=memory
        if state is None:
            block_count=tape[-1].size(1)
            state=summary,summary,summary.new_zeros(summary.size(1),1,block_count)
        trace,h1=self.controller(self.drop(self.embedding(prefixes)),state[0])
        value,first=read(self.first_query(trace),tape,self.top_blocks)
        combined=self.mix(torch.cat([trace,value],-1))
        context,h2=self.update(self.drop(combined),state[1])
        prior=self.move_prior(context,first,state[2])
        second,_=read(self.second_query(context),tape,self.top_blocks,prior=prior)
        hidden=context+self.merge(torch.cat([trace,second],-1))
        return self.project(hidden+self.mlp(hidden)),(h1,h2,first[:,-1:])
