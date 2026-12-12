"""Remove every hidden occurrence of an input already displayed verbatim."""
import argparse
import hashlib
import json
from pathlib import Path

from benchmark.evaluate import read_jsonl


def remove_duplicates(exposed,control):
    if exposed.keys()!=control.keys():
        raise ValueError("Different tasks")
    guided,plain=[],[]
    removed=0
    for uid,q in exposed.items():
        p=control[uid]
        if q["cases"]!=p["cases"] or q["split"]!="val" or p["split"]!="val":
            raise ValueError("Need the original dev case split for both conditions")
        seen={json.dumps(r["args"],sort_keys=True) for r in q["public_cases"]}
        hidden=[r for r in q["cases"] if json.dumps(r["args"],sort_keys=True) not in seen]
        if not hidden:
            raise ValueError(f"{uid}: no private probe remains")
        removed+=len(q["cases"])-len(hidden)
        guided.append(dict(q,cases=hidden))
        plain.append(dict(p,cases=hidden))
    return guided,plain,removed


def write(path,rows):
    data="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    path.write_bytes(data)
    return dict(n=len(rows),sha256=hashlib.sha256(data).hexdigest(),
                hidden_probes=sum(len(r["cases"]) for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("example_condition/cache"))
    args=parser.parse_args()
    output={}
    for s in ("broad","mbpp"):
        p=args.root/(s+"-val.jsonl")
        q=args.root/(s+"-val-clean.jsonl")
        guided,plain,removed=remove_duplicates(read_jsonl(p),read_jsonl(q))
        output[s]=dict(with_examples=write(args.root/(s+"-disjoint.jsonl"),guided),
                       clean=write(args.root/(s+"-clean-disjoint.jsonl"),plain),
                       removed_duplicate_hidden=removed)
    data=json.dumps(output,indent=2)+"\n"
    (args.root/"disjoint.json").write_text(data)
    print(data,end="")


if __name__=="__main__":
    main()
