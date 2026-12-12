"""A fixed public-example gate on candidates, with hidden probes scored last."""
import argparse
import json
from pathlib import Path
import time

import torch

from benchmark.evaluate import evaluate,individual,metrics,read_jsonl
from retrieval_rank.index import K
from retrieval_rank.selector import Selector,pick


def select(selector,prompt,public,entry):
    scores,timing=selector.rank(prompt)
    if not scores:
        return {},timing,False
    best=pick(scores,"calibrated",K)
    order=sorted(range(len(scores)),key=lambda i:(-scores[i]["calibrated"],i))
    saved=selector.examples
    passing=None
    for i in order:
        if evaluate(saved[scores[i]["id"]]["code"],public,entry)["passed"]:
            passing=i
            break
    templates={m: saved[scores[j]["id"]]["code"] for m,j in
               (("lexical",0),("rank",best),("rank_and_public",passing if passing is not None else best))}
    return templates,timing,passing is not None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    tasks=read_jsonl(args.tasks)
    if {r["split"] for r in tasks.values()}!={"val"}:
        raise ValueError("Development-only task")
    selector=Selector.load()
    code={m:{} for m in ("lexical","rank","rank_and_public")}
    filtered=0
    elapsed=0.0
    for u,r in tasks.items():
        public=[dict(p) for p in r["public_cases"]]
        hidden_args={json.dumps(h["args"],sort_keys=True) for h in r["cases"]}
        if any(json.dumps(p["args"],sort_keys=True) in hidden_args for p in public):
            raise ValueError("Visible and hidden inputs overlap")
        begin=time.process_time()
        # Search original English task, not the answers to visible probes.
        answers,_,gated=select(selector,r["prompt"].partition("\nVisible examples (not exhaustive):")[0],
                                public,r.get("entry_point","solve"))
        elapsed+=time.process_time()-begin
        filtered+=gated
        for key,answer in answers.items():
            code[key][u]=dict(id=u,code=answer)
    out={"models":{k:metrics(list(individual(tasks,p))) for k,p in code.items()},
         "query_cpu_s":round(elapsed,4),"n_with_candidate_passing_public":filtered,
         "note":"One unchanged training function. The gate uses visible examples only and falls back to original ranking."}
    raw=json.dumps(out,indent=2)+"\n"
    args.out.write_text(raw)
    print({k:v["passed"] for k,v in out["models"].items()})


if __name__=="__main__":
    main()
