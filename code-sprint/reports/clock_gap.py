"""Mechanism audit: masked boilerplate can still consume learned clock ticks."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from architecture.common import encode_source, fingerprint
from architecture.generate import load
from architecture.lex import EOS, PAD
from benchmark.evaluate import evaluate
from broad_edit_action.actions import apply
from broad_edit_action.constrained import rank
from reports.long_request import choose, LAB, EXTRA


GAP = 1024


class GapModel:
    """Insert a known irrelevant span; optionally prevent its clock movement."""
    def __init__(self, base, index, gap, compact_clock, clean_summary=False):
        self.base = base
        self.index = index
        self.gap = gap
        self.compact_clock = compact_clock
        self.clean_summary = clean_summary
        self.decode = base.decode

    def encode(self, src):
        i=self.index
        long=torch.cat((src[:,:i], self.gap, src[:,i:]), dim=1)
        if long.shape[-1]>2048:
            raise ValueError("A gap probe exceeds maximum context")
        tape=self.base.encode(long)
        if self.clean_summary:
            # Keep long-source attention unchanged. Supply only the global
            # vector from the unpadded input to distinguish pooling from reads.
            summary=self.base.encode(src)[3]
            tape=(*tape[:3],summary,*tape[4:])
        if self.compact_clock:
            # Address increment for the first token minus the implicit origin,
            # then differences for the rest. Invalid positions spend no ticks.
            address=tape[-1]
            step=torch.diff(address, dim=-1, prepend=address[..., :1]*0)
            compressed=(step*long.ne(PAD)[:,None,:]).cumsum(-1)
            tape=(*tape[:-1],compressed)
        return tape


def cut_index(vocab, prompt):
    bindings=vocab.bindings(prompt)
    prefix=prompt.rsplit("\n# ",1)[0]+"\n# "
    whole=encode_source(vocab,prompt,bindings)
    short=encode_source(vocab,prefix,bindings)
    if short[-1]!=EOS or not torch.equal(short[:-1],whole[:len(short)-1]):
        raise ValueError("Source/request token boundary did not align")
    return len(short)-1


def check(model,vocab,rows,kind):
    text=(EXTRA+" ")*32
    noise=vocab.encode(text)
    if len(noise)<GAP:
        raise ValueError("Token filler shorter than target")
    raw=torch.tensor([noise[:GAP]],dtype=torch.long)
    hidden=torch.full_like(raw,PAD)
    results={}
    outcomes={}
    modes=("original","raw_gap","masked_gap")
    if kind=="stencil":
        modes+=("mask_and_compact_clock","raw_gap_clean_summary")
    for mode in modes:
        passed=set()
        predicted={}
        for r in rows:
            prompt=r["prompt"]
            if mode=="original":
                compare=model
            else:
                index=cut_index(vocab,prompt)
                compare=GapModel(model,index,raw if mode.startswith("raw_gap") else hidden,
                                 mode=="mask_and_compact_clock", mode=="raw_gap_clean_summary")
            action,_=rank(compare,vocab,prompt)
            predicted[r["id"]]=action
            if evaluate(apply(prompt,action),r["cases"])["passed"]:
                passed.add(r["id"])
        results[mode]=len(passed)
        outcomes[mode]=(passed,predicted)
    original, actions = outcomes["original"]
    paired={}
    for mode,(passed,predicted) in outcomes.items():
        paired[mode]=dict(same_pass=len(passed&original), lost=len(original-passed),
                          gained=len(passed-original),
                          changed_actions=sum(predicted[k]!=actions[k] for k in actions))
    return results,paired


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--arch",choices=("stencil","rotary"),required=True)
    parser.add_argument("--seed",type=int,choices=(17,83),required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    tasks=LAB/"cache"/"alternate.jsonl"
    rows=choose(tasks)
    name=f"{args.arch}-{args.seed}"
    ckpt=LAB/"runs"/name/"last.pt"
    model,vocab,meta=load(ckpt)
    if meta["step"]!=1800:
        raise ValueError("Use the existing final source-linked model")
    result,paired=check(model,vocab,rows,args.arch)
    outcome=dict(arch=args.arch,seed=args.seed,n=len(rows),gap=GAP,
                 checkpoint_sha256=fingerprint(ckpt),tasks_sha256=fingerprint(tasks),
                 results=result,paired=paired)
    path=LAB/"runs"/name/"clock-gap.json"
    path.write_text(json.dumps(outcome,indent=2)+"\n")
    print(outcome,flush=True)


if __name__=="__main__":
    main()
