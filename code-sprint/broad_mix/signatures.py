"""Post-hoc API fidelity on the same closed predictions, not a selection rule."""
import argparse
import json
from pathlib import Path

import torch

from architecture.lex import SIGNATURE,formals
from benchmark.evaluate import individual,read_jsonl
from broad_mix.copy_edit import public_names
from broad_mix.final_retrieval import sealed
from broad_mix.freeze_mbpp import digest
from retrieval_rank.index import K,TRAIN_SHA
from retrieval_rank.selector import Selector,pick


def signature(prompt):
    match=SIGNATURE.match(prompt)
    if not match:
        return None
    if not match[1].strip():
        return ()
    names,end=formals(prompt)
    return names if end else None


def measure(prompts,verdicts,predictions):
    if prompts.keys()!=verdicts.keys() or predictions.keys()-prompts.keys():
        raise ValueError("Mismatched API diagnostic IDs")
    expected={u:signature(p["prompt"]) for u,p in prompts.items()}
    given={u:public_names(p["code"]) for u,p in predictions.items()}
    correct={u for u,n in expected.items() if n is not None and given.get(u)==n}
    return dict(n=len(prompts),signature_present=sum(v is not None for v in expected.values()),
                exact_formals=len(correct),functional=sum(v["passed"] for v in verdicts.values()),
                functional_and_exact_formals=sum(verdicts[u]["passed"] for u in correct))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--sealed",type=Path,default=Path("broad_mix/frozen-closed"))
    parser.add_argument("--scores",type=Path,default=Path("broad_mix/final-eval"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    plan=json.loads((args.sealed/"rank-recipe.json").read_text())
    chosen=plan["lookup"]
    checkpoint=Path(chosen["checkpoint"])
    if digest(checkpoint)!=chosen["checkpoint_sha256"] or K!=chosen["top_k"] or TRAIN_SHA!=chosen["train_sha256"]:
        raise ValueError("Mismatched closed ranker")
    rk=json.loads((args.scores/"rerank.json").read_text())
    if rk["plan_sha256"]!=digest(args.sealed/"rank-recipe.json"):
        raise ValueError("Mismatched original conditions")
    selector=Selector.load(checkpoint)
    answer={}
    for suite in plan["suites"]:
        name=suite["label"]
        prompts=sealed(Path(suite["prompts"]),suite["input_sha256"])
        q=sealed(Path(suite["tasks"]),suite["tasks_sha256"])
        lookup={k:{} for k in ("tfidf","rerank")}
        for uid,task in prompts.items():
            ordered,_=selector.rank(task["prompt"])
            if ordered:
                j=pick(ordered,"calibrated",K)
                for method,i in (("tfidf",0),("rerank",j)):
                    lookup[method][uid]=dict(id=uid,code=selector.examples[ordered[i]["id"]]["code"])
        output={}
        for m,pred in lookup.items():
            verdicts={v["id"]:v for v in individual(q,pred)}
            row=measure(prompts,verdicts,pred)
            if row["functional"]!=rk[name]["metrics"][m]["passed"]:
                raise ValueError("Unstable lookup replay")
            output[m]=row
        direct={}
        cfg=json.loads((args.sealed/(name+"-recipe.json")).read_text())
        for row in cfg["models"]:
            k=row["label"]
            p=args.scores/name
            direct[k]=measure(prompts,read_jsonl(p/(k+".details.jsonl")),read_jsonl(p/(k+".jsonl")))
        answer[name]=dict(lookup=output,direct=direct)
    encoded=json.dumps(answer,indent=2)+"\n"
    args.out.write_text(encoded)
    print({k:v["lookup"] for k,v in answer.items()})


if __name__=="__main__":
    main()
