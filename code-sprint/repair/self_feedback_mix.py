"""Use early-checkpoint mistakes on training rows as targeted repair examples."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from repair.feedback import derive, read, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,default=Path("benchmark/data/train.jsonl"))
    parser.add_argument("--subset",type=Path,default=Path("repair/cache/self-train-subset.jsonl"))
    parser.add_argument("--n",type=int,default=1536)
    parser.add_argument("--prediction",type=Path,action="append",default=[])
    parser.add_argument("--out",type=Path,default=Path("repair/cache/self-feedback-mix.jsonl"))
    args=parser.parse_args()
    train=read(args.train)
    if {r["split"] for r in train}!={"train"}:
        raise ValueError("the error-source subset must be training-only")
    # Deterministic, independent of all model outputs.
    rng=random.Random(3017)
    subset=rng.sample(train,min(args.n,len(train)))
    write(args.subset,subset)
    if not args.prediction:
        print(json.dumps({"selected":len(subset)}))
        return
    matches, seen=[], set()
    for path in args.prediction:
        predictions={r["id"]:r["code"] for r in read(path)}
        if set(predictions)!={r["id"] for r in subset}:
            raise ValueError("predictions do not cover the frozen training subset")
        _,feedback,_=derive(subset,predictions,4,True)
        for row in feedback:
            key=row["id"],row["prompt"]
            if key not in seen:
                seen.add(key)
                matches.append(dict(row,id=f'early-repair/{len(matches)}/{row["id"]}',
                                    suite="feedback"))
    write(args.out,train+matches)
    print(json.dumps(dict(direct=len(train),repairs=len(matches),
                          sha256=hashlib.sha256(args.out.read_bytes()).hexdigest())))


if __name__=="__main__":
    main()
