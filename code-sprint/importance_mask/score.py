"""Fixed unseen boilerplate audit for the matched data-augmentation experiment."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from architecture.common import encode_source, fingerprint
from architecture.generate import load
from importance_mask.prepare import HERE, UNSEEN, framed
from reports.long_request import LAB, choose, run


PIN=HERE/"frozen-models.json"
TASKS=LAB/"cache"/"alternate.jsonl"
FRAMINGS={
    "clean":lambda p:p,
    "markers_before":lambda p:framed(p,"",True),
    "markers_after":lambda p:framed(p,"",False),
    **{f"{position}_{k}": (lambda p,k=k,position=position: framed(p," ".join([UNSEEN]*k),position=="before"))
       for position in ("before","after") for k in (3,6)},
}


def paths():
    for arch in ("stencil","rotary"):
        for seed in (17,83):
            name=f"{arch}-{seed}"
            yield name, {
                "plain":LAB/"runs"/name,
                "noise_aug":HERE/"runs"/name,
            }


def freeze(rows,mode):
    d=dict(test_template_source=fingerprint(HERE/"prepare.py"),scorer_source=fingerprint(HERE/"score.py"),
           data_definition=fingerprint(HERE/"frozen-data.json"),oci_dev=fingerprint(TASKS),
           n=len(rows),framing=list(FRAMINGS),checkpoints={})
    original=json.loads((LAB/"frozen-data.json").read_text())
    augmented=json.loads((HERE/"frozen-data.json").read_text())
    expected_train={"plain":original["train"]["sha256"], "noise_aug":augmented["train_sha256"]}
    expected_vocab=fingerprint(Path("broad_edit/cache/train.jsonl"))
    expected_val=fingerprint(Path("broad_edit/cache/val.jsonl"))
    for key,models in paths():
        name,seed=key.split("-")
        basecfg=None
        for variant,root in models.items():
            cfg=json.loads((root/"config.json").read_text())
            checkpoint=root/"last.pt"
            loaded=torch.load(checkpoint,map_location="cpu",weights_only=True)
            actual=dict(model=name,seed=int(seed),threads=1,width=112,steps=1800,batch=24)
            if loaded["meta"]["step"]!=1800 or any(cfg[k]!=v for k,v in actual.items()):
                raise ValueError(f"{key}: unmatched experiment")
            pins=dict(train=expected_train[variant],vocab_train=expected_vocab,val=expected_val)
            if cfg["fingerprints"]!=pins:
                raise ValueError(f"{key}: changed corpus or vocabulary")
            sig={k:v for k,v in cfg.items()
                 if k not in ("train","out","fingerprints","recovery_engine_sha256")}
            if basecfg is not None and sig!=basecfg:
                raise ValueError(f"{key}: mismatched paired config")
            basecfg=sig
            d["checkpoints"][key+"_"+variant]=fingerprint(checkpoint)
    if mode=="freeze":
        if PIN.exists():
            raise ValueError("Already sealed")
        PIN.write_text(json.dumps(d,indent=2)+"\n")
    elif d!=json.loads(PIN.read_text()):
        raise ValueError("Frozen experiment changed")
    return d


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","score"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    rows=choose(TASKS)
    result=freeze(rows,args.mode)
    if args.mode=="freeze":
        return
    result["models"]={}
    for key,model_paths in paths():
        result["models"][key]={}
        for v,root in model_paths.items():
            model,vocab,meta=load(root/"last.pt")
            for fn in FRAMINGS.values():
                for row in rows:
                    s=fn(row["prompt"])
                    if encode_source(vocab,s,vocab.bindings(s)).numel()>2048:
                        raise ValueError("Invalid benchmark prompt length")
            result["models"][key][v]=dict(
                train_cpu_sec=meta["train_cpu_sec"], source_tokens=meta["source_tokens"],
                cases={mode:run(model,vocab,rows,fn) for mode,fn in FRAMINGS.items()})
            print(key,v, {m:x["passed"] for m,x in result["models"][key][v]["cases"].items()},flush=True)
    (HERE/"validation.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
