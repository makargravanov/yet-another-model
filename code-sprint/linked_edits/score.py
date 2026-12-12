"""Score source-linked requests on the predeclared OCI development subset."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from architecture.common import fingerprint
from architecture.generate import load
from benchmark.evaluate import read_jsonl
from broad_edit_action.constrained import score


ROOT=Path("linked_edits")
FOLDS=("literal","novel_token","linked","alternate")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--arch",choices=("stencil","rotary"),required=True)
    parser.add_argument("--seed",type=int,choices=(17,83),required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    pins=json.loads((ROOT/"frozen-data.json").read_text())
    folds={}
    for mode in FOLDS:
        path=ROOT/"cache"/(mode+".jsonl")
        if fingerprint(path)!=pins[mode]["sha256"]:
            raise ValueError(f"{mode}: wrong held corpus")
        rows=read_jsonl(path)
        if {r["split"] for r in rows.values()}!={"val"} or (
                folds and rows.keys()!=folds["literal"].keys()):
            raise ValueError(f"{mode}: wrong or mismatched development rows")
        folds[mode]=rows
    name=f"{args.arch}-{args.seed}"
    prior=Path("broad_edit_action/runs")
    models={
        "literal":prior/name,
        "semantic":prior/f"{args.arch}-semantic-mix-{args.seed}",
        "source_linked":ROOT/"runs"/name,
    }
    out={"seed":args.seed,"arch":args.arch,"data_sha256":fingerprint(ROOT/"frozen-data.json"),"models":{}}
    for model_key,root in models.items():
        p=root/"last.pt"
        config=json.loads((root/"config.json").read_text())
        model,vocab,meta=load(p)
        if meta["step"]!=1800 or config["width"]!=112 or config["seed"]!=args.seed:
            raise ValueError(f"{name}: mismatched checkpoint recipe")
        if model_key=="source_linked" and config["fingerprints"]["train"]!=pins["train"]["sha256"]:
            raise ValueError(f"{name}: changed training mix")
        out["models"][model_key] = dict(checkpoint=fingerprint(p),
                                       train_cpu_sec=meta["train_cpu_sec"],
                                       source_tokens=meta["source_tokens"],
                                       target_tokens=meta["target_tokens"],
                                       cases={k:score(model,vocab,fold) for k,fold in folds.items()})
    dest=ROOT/"runs"/name/"validation.json"
    dest.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
