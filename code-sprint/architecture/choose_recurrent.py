"""Freeze the recurrent recipe for mixed validation replication with another seed."""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint
from architecture.mixed_report import describe_run, settings
from benchmark.evaluate import read_jsonl


def choose(candidates, val):
    base = settings(candidates[0])
    if base["seed"] != 17 or base["fingerprints"]["val"] != fingerprint(val):
        raise ValueError("Selection requires seed 17 and the original mixed validation split")
    tasks = read_jsonl(val)
    if any(row.get("split") != "val" for row in tasks.values()):
        raise ValueError("Not a validation split")
    pool = {}
    for run in candidates:
        if settings(run) != base:
            raise ValueError(f"{run}: inconsistent training settings")
        report, _ = describe_run(run, tasks)
        name = "endpoint" if report["address_loss"] else report["model"]
        if name in pool or name not in ("memory", "clock", "dual", "endpoint"):
            raise ValueError(f"Unknown or duplicate candidate: {run}")
        pool[name] = dict(model=report["model"], address_loss=report["address_loss"],
                          passed=report["score"]["passed"], exact=report["score"]["exact"],
                          final_train_cpu_sec=report["train_cpu_sec"],
                          validation_predictions_sha256=fingerprint(run / "val.jsonl"))
    if set(pool) != {"memory", "clock", "dual", "endpoint"}:
        raise ValueError("Incomplete selection pool")
    chosen = max(pool, key=lambda n: (pool[n]["passed"], pool[n]["exact"], -pool[n]["final_train_cpu_sec"]))
    return dict(split="mixed validation", settings=base, candidates=pool,
                criterion="Max final pass count, then exact matches, then lower training CPU seconds",
                chosen=chosen, replication_seed=83, controls=["rotary", "rclock"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    result = choose(args.runs, args.val)
    with args.out.open("x", encoding="utf-8") as file:
        print(json.dumps(result, indent=2), file=file)
    print(result["chosen"])


if __name__ == "__main__":
    main()
