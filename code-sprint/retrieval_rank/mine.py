"""Build train-only comparison labels using only the bounded AST interpreter."""
import ast
from collections import Counter
import json
import time

from benchmark.evaluate import evaluate
from benchmark.natural_exclude import body_hash
from .index import CACHE, K, TRAIN_SHA, Index, digest, public, training


def labels(task, candidates, rows):
    """A cross positive agrees on the finite cases, not necessarily every input."""
    if task["split"] != "train":
        raise ValueError("Only training cases may supply labels")
    entry = task.get("entry_point", "solve")
    if not evaluate(task["code"], task["cases"], entry)["passed"]:
        raise ValueError("A proposed self-positive failed its training specification")
    found = []
    for c in candidates:
        source = rows[c["id"]]
        if source["id"] == task["id"] or source["split"] != "train":
            raise ValueError("Expected a distinct training candidate")
        verdict = evaluate(source["code"], task["cases"], entry)
        status = verdict["status"]
        # Never turn interpreter limits or unsupported constructs into labels.
        y = 1 if status == "pass" else 0 if status in ("wrong", "runtime") else None
        found.append(dict(c, label=y, status=status))
    return dict(id=task["id"], candidates=found)


def main():
    start = time.process_time()
    rows = training()
    bodies = [body_hash(ast.parse(t["code"]).body[0]) for t in rows.values()]
    if len(set(bodies)) != len(rows):
        raise ValueError("A train body is duplicated after local alpha-normalization")
    index = Index(public(rows))
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "pairs.jsonl"
    counts, by_positive = Counter(), Counter()
    usable = calibrated = 0
    with path.with_suffix(".tmp").open("w") as out:
        for i, row in enumerate(rows.values(), 1):
            pairs = labels(row, index.top(row["prompt"], exclude=row["id"]), rows)
            print(json.dumps(pairs, separators=(",", ":")), file=out)
            status = Counter(c["status"] for c in pairs["candidates"])
            counts.update(status)
            by_positive[status["pass"]] += 1
            if status["wrong"] + status["runtime"]:
                usable += 1
                calibrated += int(status["pass"] > 0)
            if i % 250 == 0:
                print(i, dict(counts), round(time.process_time()-start, 3), flush=True)
    path.with_suffix(".tmp").replace(path)
    report = dict(train_sha256=TRAIN_SHA, k=K, self_verified=len(rows), unique_bodies=len(set(bodies)),
                  with_negatives=usable, with_cross_positive_and_negative=calibrated,
                  cross_status=dict(counts), cross_positive_histogram=dict(sorted(by_positive.items())),
                  cpu_sec=round(time.process_time()-start, 4), pairs_sha256=digest(path))
    text = json.dumps(report, indent=2) + "\n"
    (CACHE/"mine.json").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()

