"""Fixed-step mixed validation curves. Reuses final scores, never retrains models."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint, rows
from architecture.generate import generate, load
from architecture.mixed_report import describe, settings
from benchmark.evaluate import individual, read_jsonl


def subscores(details):
    report = describe(details)
    report["by_task"] = dict(Counter(d["id"].partition("/")[0] for d in details if d["passed"]))
    report["by_challenge"] = dict(Counter(d["challenge"] for d in details if d["passed"]))
    return report


def snapshot(run, step, tasks, val_digest, cache):
    checkpoint = run / f"step-{step}.pt"
    digest = fingerprint(checkpoint)
    stem = cache / f"{run.name}-{step}"
    path = stem.with_suffix(".json")
    if path.exists():
        seen = json.loads(path.read_text())
        if seen.get("sha256") == digest and seen.get("val_sha256") == val_digest:
            return seen
    model, vocab, meta = load(checkpoint)
    if meta["step"] != step:
        raise ValueError(f"{checkpoint}: incorrect step")
    inputs = [dict(id=d["id"], prompt=d["prompt"]) for d in tasks.values()]
    cpu = time.process_time()
    predictions, stats = generate(model, vocab, inputs, batch_size=48, max_new_tokens=192)
    cpu = time.process_time() - cpu
    scores = list(individual(tasks, {row["id"]: row for row in predictions}))
    stem.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in predictions))
    report = dict(sha256=digest, val_sha256=val_digest, gen_cpu_sec=round(cpu, 4),
                  **stats, **subscores(scores))
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def final_point(run, steps, tasks, val_digest):
    meta = json.loads((run / "val.jsonl.metrics.json").read_text())
    if (meta["step"] != steps or meta["input_sha256"] != val_digest or meta["batch"] != 48
            or meta["max_new_tokens"] != 192 or meta["threads"] != 1):
        raise ValueError(f"{run}: inconsistent final checkpoint or decoding settings")
    details = read_jsonl(run / "val.details.jsonl")
    if details.keys() != tasks.keys():
        raise ValueError(f"{run}: mismatched validation IDs")
    return dict(gen_cpu_sec=round(meta["cpu_sec"], 4), capped=meta["capped"],
                generated_tokens=meta["generated_tokens"], **subscores(list(details.values())))


def curve(run, steps, tasks, val_digest, cache):
    config = json.loads((run / "config.json").read_text())
    events = {e["step"]: e for e in rows(run / "events.jsonl") if e["event"] == "train"}
    points = []
    for step in steps:
        if step not in events:
            raise ValueError(f"{run}: missing training event {step}")
        stats = (final_point(run, step, tasks, val_digest) if step == config["steps"]
                 else snapshot(run, step, tasks, val_digest, cache))
        event = events[step]
        points.append(dict(step=step, examples=event["examples"], target_tokens=event["target_tokens"],
                           train_cpu_sec=event["train_cpu_sec"],
                           **{k: v for k, v in stats.items() if k not in ("sha256", "val_sha256")}))
        print(run.name, step, points[-1]["passed"], "/", points[-1]["n"], flush=True)
    return dict(params=config["params"], model=config["model"],
                address_loss=config.get("address_loss", 0), points=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[600, 1200, 1800])
    parser.add_argument("--cache", type=Path, default=Path(__file__).parent / "runs" / "curves")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    shared = settings(args.runs[0])
    digest = fingerprint(args.val)
    if digest != shared["fingerprints"]["val"] or any(settings(p) != shared for p in args.runs):
        raise ValueError("Mismatched splits, seeds or training settings")
    tasks = read_jsonl(args.val)
    if any(row.get("split") != "val" for row in tasks.values()):
        raise ValueError("Validation curves only")
    results = {p.name: curve(p, args.steps, tasks, digest, args.cache) for p in args.runs}
    report = dict(split="mixed validation, not test", settings=shared,
                  generation=dict(greedy=True, batch=48, max_new_tokens=192, threads=1),
                  runs=results)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
