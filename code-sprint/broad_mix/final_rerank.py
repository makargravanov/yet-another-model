"""Frozen inference comparison of lexical retrieval and learned reranking."""
import argparse
import json
from pathlib import Path
import time

import torch

from benchmark.evaluate import individual,metrics
from broad_mix.final_retrieval import sealed
from broad_mix.freeze_mbpp import digest
from retrieval_rank.index import K,TRAIN_SHA
from retrieval_rank.selector import Selector,pick


def paired(a,b):
    if a.keys()!=b.keys():
        raise ValueError("Both methods must be compared on identical tasks")
    return dict(both=sum(a[k]["passed"] and b[k]["passed"] for k in a),
                lexical_only=sum(a[k]["passed"] and not b[k]["passed"] for k in a),
                rerank_only=sum(not a[k]["passed"] and b[k]["passed"] for k in a),
                neither=sum(not a[k]["passed"] and not b[k]["passed"] for k in a))


def score(data):
    lookup=data["lookup"]
    checkpoint=Path(lookup["checkpoint"])
    if (digest(checkpoint)!=lookup["checkpoint_sha256"] or K!=lookup["top_k"]
            or TRAIN_SHA!=lookup["train_sha256"]):
        raise ValueError("Frozen weights/index/search budget mismatch")
    prompts=sealed(Path(data["prompts"]),data["input_sha256"])
    if any(set(r)-{"id","prompt","entry_point"} for r in prompts.values()):
        raise ValueError("Retrieve using public prompts only.")
    t0=time.process_time()
    selector=Selector.load(checkpoint)
    build=time.process_time()-t0
    predictions={label:{} for label in ("tfidf","rerank")}
    search=rerank=0.0
    for uid,q in prompts.items():
        scores,times=selector.rank(q["prompt"])
        search+=times[0]
        rerank+=times[1]
        if not scores:
            continue
        selected=pick(scores,"calibrated",K)
        for label,j in (("tfidf",0),("rerank",selected)):
            predictions[label][uid]=dict(id=uid,code=selector.examples[scores[j]["id"]]["code"])
    tasks=sealed(Path(data["tasks"]),data["tasks_sha256"])
    if (tasks.keys()!=prompts.keys() or {r["split"] for r in tasks.values()} not in ({"test"},{"external"})
            or any(r["prompt"]!=tasks[u]["prompt"] for u,r in prompts.items())):
        raise ValueError("Prompt data and guard tasks don't agree.")
    metric={}
    verdicts={}
    for k,v in predictions.items():
        scores=list(individual(tasks,v))
        metric[k]=metrics(scores)
        verdicts[k]={r["id"]:r for r in scores}
    return dict(metrics=metric,paired=paired(verdicts["tfidf"],verdicts["rerank"]),
                seconds=dict(build=round(build,5),search=round(search,5),rerank=round(rerank,5)),
                note="Each method returns one unchanged training function. No generation or evaluator-driven selection.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    data=json.loads(args.plan.read_text())
    output={r["label"]:score(dict(r,lookup=data["lookup"])) for r in data["suites"]}
    output.update(plan_sha256=digest(args.plan))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as file:
        json.dump(output,file,indent=2)
        file.write("\n")


if __name__=="__main__":
    main()
