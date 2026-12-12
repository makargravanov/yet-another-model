"""A separate I/O-assisted task: display examples and retain disjoint probes."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from benchmark.evaluate import read_jsonl

SEED=910311


def expose(task):
    count=len(task["cases"])
    if count<3:
        raise ValueError(f"{task['id']}: need separate hidden probes")
    k=1 if count<=4 else 2
    num=int(hashlib.sha256(f"{SEED}:{task['id']}".encode()).hexdigest()[:16],16)
    reveal=set(random.Random(num).sample(range(count),k))
    visible=[c for i,c in enumerate(task["cases"]) if i in reveal]
    hidden=[c for i,c in enumerate(task["cases"]) if i not in reveal]
    entry=task.get("entry_point","solve")
    examples="\n".join(f"{entry}("+", ".join(repr(x) for x in c["args"])+
                       ") returns "+repr(c["expected"]) for c in visible)
    return dict(task,cases=hidden,public_cases=visible,prompt=task["prompt"]+
                "\nVisible examples (not exhaustive):\n"+examples),dict(task,cases=hidden)


def write(p,rows):
    data="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    p.write_bytes(data)
    return dict(n=len(rows),sha256=hashlib.sha256(data).hexdigest(),
                guard_probes=sum(len(r["cases"]) for r in rows),
                visible_examples=sum(len(r.get("public_cases",())) for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--broad",type=Path,default=Path("broad_mix/cache/broad-val.jsonl"))
    parser.add_argument("--mbpp",type=Path,default=Path("benchmark/cache/mbpp/val.jsonl"))
    parser.add_argument("--out",type=Path,default=Path("example_condition/cache"))
    args=parser.parse_args()
    pairs={}
    result={}
    args.out.mkdir(parents=True,exist_ok=True)
    for name,p in (("train",args.train),("broad-val",args.broad),("mbpp-val",args.mbpp)):
        rows=read_jsonl(p)
        if {r["split"] for r in rows.values()} != ({"train"} if name=="train" else {"val"}):
            raise ValueError("This diagnostic never reads a test split")
        if name!="train" and rows.keys()&pairs["train"]:
            raise ValueError("Train/dev collision")
        pairs[name]=set(rows)
        exposed=[expose(r) for r in rows.values()]
        result[name]=write(args.out/(name+".jsonl"),[x for x,_ in exposed])
        if name!="train":
            result[name+"-clean"]=write(args.out/(name+"-clean.jsonl"),[x for _,x in exposed])
    encoded=json.dumps(result,indent=2)+"\n"
    (args.out/"manifest.json").write_text(encoded)
    print(encoded,end="")


if __name__=="__main__":
    main()
