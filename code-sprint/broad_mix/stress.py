"""Development-only differentiating cases from bounded reference programs."""
import argparse
from itertools import combinations
import hashlib
import json
from pathlib import Path
import random

from benchmark.evaluate import evaluate, read_jsonl, same_value
from benchmark.guard import Interpreter, Limit, Rejected, prepare

SEED=89131
CAP=24


def key(value):
    return json.dumps(value,ensure_ascii=True,sort_keys=True)


def neighbors(x):
    if type(x) is int:
        return (x+1,x-1)
    if type(x) is float:
        return (round(x+.125,6),round(x-.125,6))
    if type(x) is str and x:
        return (x[:-1],x[::-1],x.swapcase())
    if type(x) is list and x:
        return (x[:-1],x[1:],x[::-1])
    return ()


def add_cases(row):
    inputs=[p["args"] for p in row["cases"]]
    known={key(x) for x in inputs}
    candidates={}
    for x in inputs:
        for i,v in enumerate(x):
            for adjusted in neighbors(v):
                y=x.copy()
                y[i]=adjusted
                serial=key(y)
                if serial not in known:
                    candidates.setdefault(serial,y)
    for x,y in combinations(inputs,2):
        for i,(l,r) in enumerate(zip(x,y)):
            if type(l) is type(r) and l!=r:
                for a,b in ((x,y),(y,x)):
                    nxt=a.copy()
                    nxt[i]=b[i]
                    serial=key(nxt)
                    if serial not in known:
                        candidates.setdefault(serial,nxt)
    serialized=sorted(candidates)
    random.Random(int(hashlib.sha256(f"{SEED}:{row['id']}".encode()).hexdigest()[:16],16)).shuffle(serialized)
    fn=prepare(row["code"],row.get("entry_point","solve"))
    extra=[]
    for s in serialized:
        x=candidates[s]
        try:
            actual=Interpreter(fn,x).run()
        except (Limit,Rejected,RecursionError,ValueError,TypeError,ArithmeticError,LookupError):
            continue
        if type(actual) not in (int,float,bool,list,str,type(None)):
            continue
        try:
            # Discard values the line-oriented JSON evaluator cannot serialize losslessly.
            if not same_value(json.loads(key(actual)),actual):
                continue
        except (TypeError, ValueError):
            continue
        new=dict(args=x,expected=actual)
        if not evaluate(row["code"],[new],row.get("entry_point","solve"))["passed"]:
            continue
        extra.append(new)
        if len(extra)==CAP:
            break
    return extra


def outcomes(tasks,predictions,probes):
    if tasks.keys()!=predictions.keys():
        raise ValueError("Prediction IDs do not match")
    n_ok=n_covered=n_stress=new_n=0
    for uid,row in tasks.items():
        gen=predictions[uid]["code"]
        entry=row.get("entry_point","solve")
        if not evaluate(gen,row["cases"],entry)["passed"]:
            continue
        n_ok+=1
        new=probes[uid]
        if new:
            n_covered+=1
            new_n+=len(new)
            n_stress+=evaluate(gen,new,entry)["passed"]
    return dict(original_passed=n_ok,original_passed_with_probes=n_covered,
                stress_passed=n_stress,new_probes_on_covered_tasks=new_n)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("predictions",nargs="+",type=Path)
    args=parser.parse_args()
    tasks=read_jsonl(args.tasks)
    if {r["split"] for r in tasks.values()} != {"val"}:
        raise ValueError("Reference differential probe is internal dev only.")
    probes={u:add_cases(r) for u,r in tasks.items()}
    keys=[p.parent.name for p in args.predictions]
    if len(set(keys))!=len(keys):
        raise ValueError("Use checkpoints with unique named run paths.")
    result={
        "n":len(tasks),"new_cases":sum(map(len,probes.values())),
        "tasks_with_probe":sum(map(bool,probes.values())),
        "cases_sha256":hashlib.sha256(key(probes).encode()).hexdigest(),
        "note":"Differential reference consistency on perturbed valid literal inputs, not benchmark validity or formal equivalence.",
        "models":{k:outcomes(tasks,read_jsonl(p),probes) for k,p in zip(keys,args.predictions)},
    }
    encoded=json.dumps(result,indent=2)+"\n"
    args.out.write_text(encoded)
    print(encoded,end="")


if __name__=="__main__":
    main()
