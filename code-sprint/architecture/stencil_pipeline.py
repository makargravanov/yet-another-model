"""Small pipeline: closest-CPU checkpoint comparisons for the stencil pilot."""
import argparse
import json
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint, rows
from architecture.curves import snapshot
from architecture.mixed_report import settings
from architecture.stencil_compare import budget_point
from architecture.summarize import completed
from benchmark.evaluate import read_jsonl


def checkpoints(run):
    records = rows(run / "events.jsonl")
    return [e for e in records if e["event"] == "train" and
            ((run / f"step-{e['step']}.pt").is_file() or e["step"] == records[-1]["step"])]


def compare(run, baseline, tasks, val_digest, cache):
    config = settings(run)
    if settings(baseline) != config or config["fingerprints"]["val"] != val_digest:
        raise ValueError(f"{baseline}: different settings")
    left, _ = completed(run)
    right, _ = completed(baseline)
    budget = min(left["train_cpu_sec"], right["train_cpu_sec"])
    selected = []
    for path, model in ((run, left), (baseline, right)):
        event = budget_point(checkpoints(path), budget, strict=False)
        step = event["step"]
        if step == config["steps"]:
            result = model
            seconds = model["gen_cpu_sec"]
        else:
            result = snapshot(path, step, tasks, val_digest, cache)
            seconds = result["gen_cpu_sec"]
        selected.append(dict(run=path.name, step=step, cpu_sec=event["train_cpu_sec"],
                             target_tokens=event["target_tokens"], gen_cpu_sec=seconds,
                             passed=result["passed"], exact=result["exact"]))
    return dict(target_sec=budget, stencil=selected[0], control=selected[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, default=Path("benchmark/data/val.jsonl"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("stencil_pipeline_cpu.json"))
    parser.add_argument("--runs", type=Path, default=Path(__file__).with_name("runs"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    tasks = read_jsonl(args.val)
    if any(row.get("split") != "val" for row in tasks.values()):
        raise ValueError("Validation only")
    digest = fingerprint(args.val)
    cache = args.runs / "pilot-cost"
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in (17, 83):
        for tag in ("mechanism", "symbols"):
            candidate = args.runs / f"{tag}-stencil-{seed}"
            plain = "strong" if tag == "mechanism" else tag
            for name in (f"{plain}-rotary-{seed}", f"{tag}-rclock-{seed}"):
                record = compare(candidate, args.runs / name, tasks, digest, cache)
                records.append(record)
                print(record, flush=True)
    report = dict(split="pipeline validation, not test", val_sha256=digest, n=len(tasks),
                  rule="Nearest saved training CPU time to smaller final time, may exceed it",
                  comparisons=records)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
