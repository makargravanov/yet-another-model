"""Decode exactly two trained actions against original visible code."""
import argparse
import hashlib
import json
from pathlib import Path

from benchmark.evaluate import read_jsonl
from compound_edits.prepare import apply


def decode(prompt,raw):
    if "\n# " not in prompt:
        return ""
    source=prompt.rsplit("\n# ",1)[0]
    lines=raw.strip().splitlines()
    if len(lines)!=2:
        return ""
    ops=[]
    for line in lines:
        words=line.split()
        if len(words)!=4 or words[0]!="PATCH" or words[2]!="TO":
            return ""
        ops.append((words[1],words[3]))
    return apply(source,ops) or ""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--predictions",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    tasks,pred=map(read_jsonl,(args.tasks,args.predictions))
    if {r["split"] for r in tasks.values()}!={"val"} or tasks.keys()!=pred.keys():
        raise ValueError("This controlled compound exercise only uses development tasks.")
    rows=[dict(id=u,code=decode(tasks[u]["prompt"],p["code"])) for u,p in pred.items()]
    raw="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    args.out.write_bytes(raw)
    print(json.dumps(dict(n=len(rows),compiled=sum(bool(r["code"]) for r in rows),
                          decoded_sha256=hashlib.sha256(raw).hexdigest())))


if __name__=="__main__":
    main()
