"""Small MBPP prompt-only retrieval comparator (never executes candidate Python)."""
import argparse
import ast
from collections import Counter
import json
import math
from pathlib import Path
import re
import time

from benchmark.evaluate import evaluate, read_jsonl

HEADER = re.compile(r"Implement the Python function (solve\([^\n]*\))\.\n")
WORD = re.compile(r"[a-z0-9]+")
STOP = set("a an and are for from given in is it of or python the to write function".split())


def prompt_features(row):
    header = HEADER.match(row["prompt"])
    if not header:
        raise ValueError(f"{row['id']}: missing public signature")
    signature = ast.parse(header[1], mode="eval").body
    if not isinstance(signature, ast.Call) or signature.keywords:
        raise ValueError("Expected positional signature")
    words = [s for s in WORD.findall(row["prompt"][header.end():].lower()) if s not in STOP]
    s = " ".join(words)
    return len(signature.args), (Counter(words), Counter(s[i:i+3] for i in range(len(s)-2)))


def weight(counters):
    df = Counter(k for c in counters for k in c)
    return {k: 1 + math.log((1 + len(counters)) / (1 + n)) for k, n in df.items()}


def vector(counter, idf):
    coordinates = {s: (1 + math.log(n))*idf[s] for s,n in counter.items() if s in idf}
    norm = math.sqrt(sum(x*x for x in coordinates.values())) or 1
    return {s: x/norm for s,x in coordinates.items()}


def cosine(x,y):
    return sum(v*y.get(k, 0) for k,v in x.items())


def retrieval(train, prompts):
    raw = [(r, *prompt_features(r)) for r in train]
    idf = [weight([f[i] for _,_,f in raw]) for i in range(2)]
    index = [(r, arity, [vector(f, w) for f,w in zip(features,idf)]) for r,arity,features in raw]
    result = {}
    for task in prompts:
        arity, features = prompt_features(task)
        q = [vector(f,w) for f,w in zip(features,idf)]
        candidates = [
            (0.65*cosine(v[0],q[0]) + 0.35*cosine(v[1],q[1]), r["id"], r["code"])
            for r, n, v in index if n==arity
        ]
        result[task["id"]] = sorted(candidates, key=lambda a: (-a[0], a[1]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("benchmark/cache/mbpp/train.jsonl"))
    parser.add_argument("--dev", type=Path, default=Path("benchmark/cache/mbpp/val.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train, dev = (read_jsonl(p) for p in (args.train,args.dev))
    if train.keys() & dev.keys() or {r["split"] for r in train.values()} != {"train"}:
        raise ValueError("Requires disjoint training examples.")
    if {r["split"] for r in dev.values()} != {"val"}:
        raise ValueError("Development-only retrieval diagnostic.")
    started = time.process_time()
    picks = retrieval(list(train.values()), [dict(id=r["id"],prompt=r["prompt"]) for r in dev.values()])
    elapsed = time.process_time() - started
    rows = []
    for id_, task in dev.items():
        scores = [evaluate(code,task["cases"])["passed"] for _,_,code in picks[id_]]
        rows.append((id_, len(scores), next((i+1 for i,v in enumerate(scores) if v),None)))
    result = {
        "train": len(train), "validation": len(dev), "prompt_only_cpu_seconds": round(elapsed,6),
        "nearest_pass_at_1": sum(rank == 1 for _,_,rank in rows),
        "oracle_at_5": sum(rank is not None and rank <= 5 for _,_,rank in rows),
        "oracle_all": sum(rank is not None for _,_,rank in rows),
        "note": "The last two diagnostics see the validator and are not deployable scores; candidates retain train parameter names, scorer invokes positionally.",
        "details": [dict(id=u, n_candidates=n, first_passing_rank=r) for u,n,r in rows],
    }
    encoded = json.dumps(result, indent=2)+"\n"
    args.out.write_text(encoded)
    print(encoded,end="")


if __name__ == "__main__":
    main()
