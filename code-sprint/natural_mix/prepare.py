"""One fixed-budget paired mixture of synthetic tasks and checked natural tasks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random


def load(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def emit(path,rows):
    data="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    path.write_bytes(data)
    return dict(n=len(rows),sha256=hashlib.sha256(data).hexdigest(),
                families=Counter(r.get("suite",r["family"]) for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=Path("combined/cache/train.jsonl"))
    parser.add_argument("--natural",type=Path,default=Path("benchmark/cache/mbpp/train.jsonl"))
    parser.add_argument("--out",type=Path,default=Path("natural_mix/cache"))
    parser.add_argument("--fraction",type=float,default=0.20)
    args=parser.parse_args()
    base,natural=load(args.base),load(args.natural)
    if {r["split"] for r in base+natural}!={"train"}:
        raise ValueError("Both inputs must be explicitly train-only")
    if len(natural)<50:
        raise ValueError("Too few independently checked natural examples for this arm")
    if not 0<args.fraction<1:
        raise ValueError("invalid mixture")
    if len({r["id"] for r in natural})!=len(natural):
        raise ValueError("duplicate natural ID")
    n=round(len(base)*args.fraction)
    positions=random.Random(855701).sample(range(len(base)),n)
    rotation=natural.copy()
    random.Random(912217).shuffle(rotation)
    mixed=base.copy()
    for i,where in enumerate(positions):
        row=rotation[i%len(rotation)]
        mixed[where]=dict(row,id=f'aux-natural/{i}/{row["id"]}',suite="verified_natural")
    vocabulary=base+[dict(r,id="vocab-natural/"+r["id"],suite="verified_natural") for r in natural]
    args.out.mkdir(parents=True,exist_ok=True)
    metadata={key:emit(args.out/(key+".jsonl"),rows) for key,rows in
              (("control",base),("mixed",mixed),("vocab",vocabulary))}
    metadata["fraction"]=args.fraction
    metadata["distinct_natural"]=len(natural)
    metadata["replacement_seed"]=855701
    metadata["rotation_seed"]=912217
    (args.out/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
