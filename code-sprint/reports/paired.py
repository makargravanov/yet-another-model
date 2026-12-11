"""Pair greedy functional decisions on the same task IDs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


def load_map(path):
    records = {}
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            key = row["id"]
            if key in records:
                raise ValueError(f"{path}:{lineno}: duplicate id {key}")
            records[key] = row
    if not records:
        raise ValueError(f"{path}: empty data")
    return records


def score(tasks, predictions, judge):
    model = {}
    for id_, row in tasks.items():
        prediction = predictions.get(id_)
        if prediction is None:
            model[id_] = dict(passed=False, status="missing")
        else:
            model[id_] = judge(prediction.get("code", ""), row["cases"],
                                row.get("entry_point", "solve"))
    return model


def comparison(tasks, a, b, groups=("suite", "family", "challenge"), examples=4):
    accumulators = defaultdict(Counter)
    pairs = []
    for id_, row in tasks.items():
        left, right = a[id_]["passed"], b[id_]["passed"]
        label = "both" if left and right else "a_only" if left else "b_only" if right else "neither"
        keys = ["all"] + [f"{k}/{row[k]}" for k in groups if k in row]
        for key in keys:
            group = accumulators[key]
            group[label] += 1
            group["total"] += 1
        if label in ("a_only", "b_only") and sum(ex["direction"]==label for ex in pairs) < examples:
            pairs.append({"id":id_, "direction":label, "prompt":row["prompt"],
                          "a_status":a[id_]["status"],"b_status":b[id_]["status"]})
    for group in accumulators.values():
        group["a_pass"] = group["both"] + group["a_only"]
        group["b_pass"] = group["both"] + group["b_only"]
    return dict(paired=accumulators, discordant_examples=pairs,
                a_status=Counter(x["status"] for x in a.values()),
                b_status=Counter(x["status"] for x in b.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",type=Path)
    parser.add_argument("a",type=Path)
    parser.add_argument("b",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from benchmark.evaluate import evaluate

    tasks, a, b = map(load_map,(args.tasks,args.a,args.b))
    for pred in (a,b):
        extra = set(pred)-set(tasks)
        if extra:
            raise ValueError(f"predictions include {len(extra)} unexpected ids")
    result = comparison(tasks,score(tasks,a,evaluate),score(tasks,b,evaluate))
    for row in result["discordant_examples"]:
        key = row["id"]
        row["a_output"] = a.get(key,{}).get("code","")
        row["b_output"] = b.get(key,{}).get("code","")
    result["checksums"]={k:hashlib.sha256(v.read_bytes()).hexdigest()
                         for k,v in (("tasks",args.tasks),("a",args.a),("b",args.b))}
    rendered=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(rendered)
    print(rendered,end="")


if __name__=="__main__":
    main()
