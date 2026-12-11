"""Evaluate training snapshots nearest a shared CPU budget, without using scores to choose.

Unlike equal-update runs, the two runs may have reached different LR schedule
fractions. Both LR schedules should have been fixed before this comparison.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint, rows
from architecture.generate import generate, load
from benchmark.evaluate import individual, metrics


def available(run):
    result = []
    for path in [*run.glob("step-*.pt"), run / "last.pt"]:
        data = torch.load(path, weights_only=True, map_location="meta")
        if data["meta"]["event"] != "train":
            raise ValueError(f"{path} is not a training checkpoint")
        result.append((data["meta"]["train_cpu_sec"], path, data))
    return sorted(result, key=lambda x: x[0])


def select(left, right, cap=None):
    """Last available snapshot at or below the common CPU cap."""
    budget = min(left[-1][0], right[-1][0])
    if cap is not None:
        budget = min(budget, cap)
    chosen = []
    for candidates in (left, right):
        feasible = [row for row in candidates if row[0] <= budget]
        if not feasible:
            raise ValueError(f"No saved snapshot under {budget:.3f}s for {candidates[0][1]}")
        chosen.append(feasible[-1])
    return budget, chosen


def evaluate_snapshot(snapshot, tasks, output):
    cpu_sec, path, data = snapshot
    model, vocab, meta = load(path)
    prompts = [dict(id=d["id"], prompt=d["prompt"]) for d in tasks.values()]
    start = time.process_time()
    predictions, stats = generate(model, vocab, prompts)
    stats["generation_cpu_sec"] = time.process_time() - start
    scores = list(individual(tasks, {row["id"]: row for row in predictions}))
    for name, records in (("predictions", predictions), ("scores", scores)):
        output.with_suffix(f".{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return dict(model=data["config"]["model"], params=data["config"]["params"],
                cpu_sec=cpu_sec, step=meta["step"], lr=meta["lr"], examples=meta["examples"],
                target_tokens=meta["target_tokens"], checkpoint=path.name,
                sha256=fingerprint(path), **stats, **metrics(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap", type=float)
    args = parser.parse_args()
    torch.set_num_threads(1)
    budget, chosen = select(available(args.left), available(args.right), args.cap)
    a, b = [entry[2] for entry in chosen]
    for key in ("seed", "batch", "threads", "width", "lr", "steps", "presteps", "dropout"):
        if a["config"].get(key) != b["config"].get(key):
            raise ValueError(f"Different {key}")
    for key in ("move_header", "byte_rate"):
        if a["config"].get(key, 0) != b["config"].get(key, 0):
            raise ValueError(f"Different {key} augmentation")
    for key in ("train", "val", "corpus", "vocab_train"):
        if a["config"]["fingerprints"].get(key) != b["config"]["fingerprints"].get(key):
            raise ValueError(f"Different {key} data")
    if a["tokens"] != b["tokens"] or a["config"].get("symbols", 0) != b["config"].get("symbols", 0):
        raise ValueError("Tokenizers differ")
    if fingerprint(args.val) != a["config"]["fingerprints"]["val"]:
        raise ValueError("Input must match the training-time validation split")
    tasks = {r["id"]: r for r in rows(args.val)}
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(seed=a["config"]["seed"], budget_cpu_sec=budget,
                  left=evaluate_snapshot(chosen[0], tasks, args.out / "left"),
                  right=evaluate_snapshot(chosen[1], tasks, args.out / "right"))
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
