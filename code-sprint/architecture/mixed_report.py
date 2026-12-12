"""Summarize paired validation only. Never read a test split or checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint, rows
from benchmark.evaluate import read_jsonl


def describe(records):
    return dict(n=len(records), passed=sum(r["passed"] for r in records),
                exact=sum(r["exact"] for r in records),
                syntax=sum(r["syntax_valid"] for r in records),
                statuses=dict(Counter(r["status"] for r in records)))


def settings(run):
    key = json.loads((run / "config.json").read_text())
    result = {k: key.get(k, 0) for k in (
        "seed", "width", "batch", "steps", "threads", "symbols", "lr", "dropout",
        "presteps", "init", "move_header", "byte_rate", "fingerprints")}
    # Preserve the frozen numeric-only report format, but do not conflate
    # later experiments with argument aliases and their unbound controls.
    if key.get("arg_slots") or key.get("arg_control"):
        result.update(arg_slots=key.get("arg_slots", 0), arg_control=key.get("arg_control", False))
    return result


def describe_run(run, tasks):
    config = json.loads((run / "config.json").read_text())
    final = rows(run / "events.jsonl")[-1]
    details = read_jsonl(run / "val.details.jsonl")
    generation = json.loads((run / "val.jsonl.metrics.json").read_text())
    if details.keys() != tasks.keys():
        raise ValueError(f"{run}: unmatched task IDs")
    if generation["step"] != config["steps"] or final["step"] != config["steps"]:
        raise ValueError(f"{run}: unfinished training or interim checkpoint")
    if generation["input_sha256"] != config["fingerprints"]["val"]:
        raise ValueError(f"{run}: different validation data")
    groups = sorted({key.split("/", 1)[0] for key in details})
    by_task = {group: describe([d for key, d in details.items() if key.startswith(group + "/")])
               for group in groups}
    model = dict(model=config["model"], params=config["params"], address_loss=config.get("address_loss", 0),
                 examples=final["examples"], target_tokens=final["target_tokens"],
                 train_cpu_sec=final["train_cpu_sec"], gen_cpu_sec=round(generation["cpu_sec"], 4),
                 generation_cap=generation["max_new_tokens"], capped=generation["capped"],
                 score=describe(list(details.values())), by_task=by_task)
    return model, details


def compare(tasks, candidate, reference, scores, baseline):
    changes = {key: scores[key]["passed"] - baseline[key]["passed"] for key in tasks}
    left = read_jsonl(candidate / "val.jsonl")
    right = read_jsonl(reference / "val.jsonl")
    examples = []
    for direction in (1, -1):
        ids = [key for key, gap in changes.items() if gap == direction]
        if ids:
            # Deterministic output selection for readability, not another score.
            key = min(ids, key=lambda uid: (len(tasks[uid]["prompt"]), uid))
            examples.append(dict(id=key, prompt=tasks[key]["prompt"], candidate_passed=(direction == 1),
                                 candidate=left[key]["code"], reference=right[key]["code"]))
    return dict(candidate_only=sum(gap > 0 for gap in changes.values()),
                reference_only=sum(gap < 0 for gap in changes.values()),
                both=sum(scores[key]["passed"] and baseline[key]["passed"] for key in changes),
                neither=sum(not scores[key]["passed"] and not baseline[key]["passed"] for key in changes),
                shortest_disagreements=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    settings_ref = settings(args.reference)
    if settings_ref["fingerprints"]["val"] != fingerprint(args.val):
        raise ValueError("Mismatched validation file")
    tasks = read_jsonl(args.val)
    if any(row.get("split") != "val" for row in tasks.values()):
        raise ValueError("Validation only")
    ref, baseline = describe_run(args.reference, tasks)
    result = dict(split="mixed validation, not held-out test", settings=settings_ref,
                  reference=ref, candidates={})
    for run in args.runs:
        if settings(run) != settings_ref:
            raise ValueError(f"{run}: mismatched training conditions")
        model, scores = describe_run(run, tasks)
        for key in ("examples", "target_tokens", "generation_cap"):
            if model[key] != ref[key]:
                raise ValueError(f"{run}: different {key}")
        model["vs_reference"] = compare(tasks, run, args.reference, scores, baseline)
        result["candidates"][run.name] = model
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
