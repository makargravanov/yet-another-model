"""Blind, second transfer audit for the source-linked wording study."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from architecture.common import fingerprint
from architecture.generate import load
from benchmark.evaluate import evaluate, read_jsonl
from broad_edit.prepare import KINDS,rules
from broad_edit_action.actions import apply,build_action
from broad_mix.prepare import group_key
from edit_transfer.diagnose import audit
from edit_transfer.run import fixtures as previous_fixtures, measured
from linked_edits.practical_cases import FIXTURES


HERE=Path("linked_edits")
PIN=HERE/"practical-frozen.json"
CACHE=Path("broad_edit/cache")


def fixtures():
    kinds={(edit.old,edit.new):KINDS[edit.family] for edit in rules()}
    rows=[]
    for family,source,changes in FIXTURES:
        refs=[apply(source+"\n# test",build_action(a,b)) for _,a,b,_ in changes]
        for i,(text,old,new,io) in enumerate(changes):
            tests=[dict(args=x,expected=y) for x,y in io]
            if not (refs[i] and evaluate(refs[i],tests)["passed"]) or (
                    evaluate(refs[1-i],tests)["passed"] or evaluate(source,tests)["passed"]):
                raise ValueError(f"{family}: wrong reference or non-distinguishing test")
            base=source+"\n# "
            end=" Return the full function."
            explicit=f"Replace the {kinds[old,new]} {old} with {new}."
            rows.append((family, dict(natural=base+text+end,explicit=base+explicit+end), source,refs[i],tests))
    return rows


def model_paths():
    base=Path("broad_edit_action/runs")
    for a in ("stencil","rotary"):
        for s in (17,83):
            name=f"{a}-{s}"
            yield name+"-literal",base/name/"last.pt"
            yield name+"-semantic",base/f"{a}-semantic-mix-{s}"/"last.pt"
            yield name+"-linked",HERE/"runs"/name/"last.pt"


def freeze_inputs(rows, mode):
    train=CACHE/"train.jsonl"
    archive=read_jsonl(train)
    shapes = {group_key(r[k]) for r in archive.values() for k in ("original","code")}
    shapes.update(group_key(s) for _,_,x,y,_ in previous_fixtures() for s in (x,y))
    matches=[family for family,_,a,b,_ in rows if group_key(a) in shapes or group_key(b) in shapes]
    if matches:
        raise ValueError(f"Exact normalized structure matches: {matches}")
    deps=("linked_edits/practical.py","linked_edits/practical_cases.py",
          "edit_transfer/run.py","edit_transfer/diagnose.py",
          "broad_edit_action/constrained.py","broad_edit/cache/train.jsonl")
    info=dict(cases=len(rows),families=len(FIXTURES),normalized_matches=0,
              inputs={p:fingerprint(Path(p)) for p in deps},
              uniform=audit(rows),models={k:fingerprint(p) for k,p in model_paths()})
    for k,p in model_paths():
        meta=torch.load(p,map_location="cpu",weights_only=True)["meta"]
        if meta["step"]!=1800:
            raise ValueError(f"Incomplete checkpoint: {k}")
    if mode=="freeze":
        if PIN.exists():
            raise ValueError("Already frozen")
        PIN.write_text(json.dumps(info,indent=2)+"\n")
    elif json.loads(json.dumps(info))!=json.loads(PIN.read_text()):
        raise ValueError("Freeze does not match the current evaluation")
    return info


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","score"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    rows=fixtures()
    result=freeze_inputs(rows,args.mode)
    if args.mode=="freeze":
        return
    result["outcomes"]={}
    for k,p in model_paths():
        model,vocab,_=load(p)
        result["outcomes"][k]={
            style:{m:measured(rows,model,vocab,style,m) for m in ("greedy","constrained")}
            for style in ("explicit","natural")
        }
        print(k,result["outcomes"][k]["natural"],flush=True)
    (HERE/"practical-validation.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
