"""Measure sensitivity to harmless boilerplate before or after a linked edit."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch

from architecture.common import encode_source, fingerprint
from architecture.generate import load
from benchmark.evaluate import evaluate, read_jsonl
from broad_edit_action.actions import apply
from broad_edit_action.constrained import rank


LAB = Path("linked_edits")
EXTRA = ("The planning notes concern presentation and coordination only. "
         "The community documentation and design meeting are discussed separately. "
         "No other changes are requested by the background notes.")


def choose(path):
    groups=defaultdict(list)
    for r in read_jsonl(path).values():
        if r["split"]!="val":
            raise ValueError("This is an OCI-development diagnostic, not test tuning")
        groups[r["family"]].append(r)
    return [r for f,x in sorted(groups.items()) for r in
            sorted(x,key=lambda r:hashlib.sha256(("long-request-v1:"+r["id"]).encode()).hexdigest())[:8]]


def insert(prompt, placement, repeats):
    src, request = prompt.rsplit("\n# ",1)
    note = (" "+EXTRA)*repeats
    if placement=="before":
        return src+"\n# Background:"+note+" Requested edit: "+request
    return src+"\n# Requested edit: "+request+" Background:"+note


def run(model,vocab,rows,fn):
    passed=0
    status=Counter()
    lens=[]
    seconds=0
    for r in rows:
        prompt=fn(r["prompt"])
        lengths=encode_source(vocab,prompt,vocab.bindings(prompt)).numel()
        if lengths>2048:
            raise ValueError("Timing is limited to 2,048 tokens")
        lens.append(lengths)
        start=time.process_time()
        action,k=rank(model,vocab,prompt)
        seconds+=time.process_time()-start
        result=evaluate(apply(prompt,action),r["cases"])
        passed+=result["passed"]
        status[result["status"]]+=1
    return dict(passed=passed,n=len(rows),statuses=status,cpu_sec=round(seconds,4),
                min_tokens=min(lens),max_tokens=max(lens),avg_tokens=round(sum(lens)/len(lens),2))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--arch",choices=("stencil","rotary"),required=True)
    parser.add_argument("--seed",type=int,choices=(17,83),required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    path=LAB/"cache"/"alternate.jsonl"
    rows=choose(path)
    name=f"{args.arch}-{args.seed}"
    p=LAB/"runs"/name/"last.pt"
    model,vocab,meta=load(p)
    if meta["step"]!=1800:
        raise ValueError("Use the existing final source-linked model")
    out=dict(arch=args.arch,seed=args.seed,checkpoint=fingerprint(p),
             data_sha256=fingerprint(path),selected_n=len(rows),variants={})
    variants={"base":lambda x:x}
    # A same-marker, zero-padding control separates words from framing.
    variants["same_marker"]=lambda x:insert(x,"after",0)
    for k in (1,4,10):
        for where in ("before","after"):
            variants[f"{where}-{k}"]=lambda x,where=where,k=k:insert(x,where,k)
    # Reject an overlong cohort before comparing any outcomes.
    for fn in variants.values():
        for row in rows:
            text=fn(row["prompt"])
            if encode_source(vocab,text,vocab.bindings(text)).numel()>2048:
                raise ValueError("A proposed cohort is beyond the model context")
    for mode,fn in variants.items():
        out["variants"][mode]=run(model,vocab,rows,fn)
    path=LAB/"runs"/name/"long-request.json"
    path.write_text(json.dumps(out,indent=2)+"\n")
    print(name,out["variants"],flush=True)


if __name__=="__main__":
    main()
