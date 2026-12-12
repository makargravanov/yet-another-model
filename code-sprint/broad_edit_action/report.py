"""Summarize edit actions without publishing raw program/case artifacts."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

from benchmark.evaluate import read_jsonl
from broad_edit_action.actions import apply


def stats(run,condition,tasks):
    result=read_jsonl(run/(condition+".details.jsonl"))
    raw=read_jsonl(run/(condition+"-actions.jsonl"))
    if tasks.keys()!=result.keys() or tasks.keys()!=raw.keys():
        raise ValueError(f"{run}: inconsistent edit requests and predictions")
    metrics=json.loads((run/(condition+"-actions.jsonl.metrics.json")).read_text())
    by=defaultdict(Counter)
    repeated=defaultdict(list)
    same_site=defaultdict(list)
    for k,q in tasks.items():
        v=result[k]["passed"]
        by[q["family"]]["n"]+=1
        by[q["family"]]["passed"]+=v
        repeated[q["source"]].append(v)
        same_site[q["source"],q["old"]].append((v,raw[k]["code"].strip()))
    n_pairs=sum(len(g)==2 for g in repeated.values())
    both=sum(len(g)==2 and all(g) for g in repeated.values())
    same_pairs=[g for g in same_site.values() if len(g)==2]
    true_same_site=sum(all(v for v,_ in g) for g in same_pairs)
    no_change=sum(g[0][1]==g[1][1] for g in same_pairs)
    t=time.process_time()
    compiled=sum(bool(apply(tasks[u]["prompt"],r["code"])) for u,r in raw.items())
    elapsed=time.process_time()-t
    return dict(n=len(tasks),passed=sum(r["passed"] for r in result.values()),pairs=n_pairs,
                both_variants=both,same_site_pairs=len(same_pairs),same_site_both=true_same_site,
                same_site_same_output=no_change,compiled=compiled,by_family=by,decoded_tokens=metrics["generated_tokens"],
                greedy_cpu_sec=metrics["cpu_sec"],compiler_cpu_sec=round(elapsed,6))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("runs",type=Path,nargs="+")
    args=parser.parse_args()
    tasks={c:read_jsonl(p) for c,p in {
        "val":"broad_edit/cache/val.jsonl","paraphrase":"broad_edit/cache/paraphrase.jsonl",
        "semantic":"broad_edit_action/cache/semantic.jsonl",
    }.items()}
    output={}
    for run in args.runs:
        cfg=json.loads((run/"config.json").read_text())
        e=json.loads((run/"events.jsonl").read_text().splitlines()[-1])
        if e["step"]!=cfg["steps"]:
            raise ValueError(f"{run}: unfinished")
        row=dict(model=cfg["model"],params=cfg["params"],width=cfg["width"],seed=cfg["seed"],
                 steps=e["step"],train_cpu_sec=e["train_cpu_sec"],source_tokens=e["source_tokens"],
                 target_tokens=e["target_tokens"],fingerprints=cfg["fingerprints"])
        row["dev"]={c:stats(run,c,t) for c,t in tasks.items()}
        output[run.name]=row
        print(run.name,{c:(m["passed"],m["n"]) for c,m in row["dev"].items()},row["train_cpu_sec"])
    args.out.write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
