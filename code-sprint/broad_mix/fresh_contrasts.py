"""Summarize already-frozen practical probe pairs, never select a model."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path

from benchmark.evaluate import read_jsonl
from broad_mix.freeze_mbpp import digest


def count(tasks,details):
    if tasks.keys()!=details.keys():
        raise ValueError("Unexpected or incomplete task verdict set")
    groups=defaultdict(list)
    for uid,q in tasks.items():
        if q["paired"]:
            groups[q["group"]].append(bool(details[uid]["passed"]))
    if any(len(g)!=2 for g in groups.values()):
        raise ValueError("Every contrast group must preserve both variants")
    out=Counter(sum(g) for g in groups.values())
    return dict(pairs=len(groups),both=out[2],only_one=out[1],neither=out[0])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--tasks-sha",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("verdicts",type=Path,nargs="+")
    args=parser.parse_args()
    if digest(args.tasks)!=args.tasks_sha:
        raise ValueError("Unexpected frozen practical tasks")
    tasks=read_jsonl(args.tasks)
    pairs={p.name.removesuffix(".details.jsonl"):count(tasks,read_jsonl(p)) for p in args.verdicts}
    if len(pairs)!=len(args.verdicts):
        raise ValueError("Verdict sets must have unique names.")
    args.out.write_text(json.dumps(pairs,indent=2)+"\n")


if __name__=="__main__":
    main()
