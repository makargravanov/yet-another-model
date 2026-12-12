"""Probe the two dual-reader gates at inference on fixed mixed-validation inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint
from architecture.generate import generate, load
from architecture.mixed_report import describe, describe_run, settings
from benchmark.evaluate import individual, read_jsonl

# The policy returns pre-sigmoid logits for both reads. No checkpoint is changed.
LOGITS = {"always_cursor": -torch.inf, "half": 0.0, "always_clock": torch.inf}


def summarize(scores):
    passed = [r for r in scores if r["passed"]]
    return dict(**describe(scores),
                by_task=dict(Counter(r["id"].partition("/")[0] for r in passed)),
                by_challenge=dict(Counter(r["challenge"] for r in passed)))


def force(model, vocab, inputs, logit):
    def replace(_module, _args, logits):
        return torch.full_like(logits, logit)

    with model.policy.register_forward_hook(replace):
        predictions, _ = generate(model, vocab, inputs)
    return {p["id"]: p for p in predictions}


def probe(run, tasks, cache):
    checkpoint = run / "last.pt"
    config = settings(run)
    report, original = describe_run(run, tasks)
    generation = json.loads((run / "val.jsonl.metrics.json").read_text())
    model, vocab, meta = load(checkpoint)
    if (report["model"] != "dual" or meta["step"] != config["steps"]
            or generation["checkpoint_sha256"] != fingerprint(checkpoint)
            or generation["batch"] != 48 or generation["max_new_tokens"] != 192):
        raise ValueError(f"{run}: expected final dual checkpoint and paired generation settings")
    reference = read_jsonl(run / "val.jsonl")
    if reference.keys() != tasks.keys():
        raise ValueError("Unmatched original predictions")
    inputs = [dict(id=t["id"], prompt=t["prompt"]) for t in tasks.values()]
    scores = dict(learned=summarize(list(original.values())))
    for label, logit in LOGITS.items():
        predictions = force(model, vocab, inputs, logit)
        records = [dict(r, code=predictions[r["id"]]["code"])
                   for r in individual(tasks, predictions)]
        same = sum(predictions[k]["code"] == reference[k]["code"] for k in tasks)
        scores[label] = dict(identical_outputs=same, **summarize(records))
        path = cache / f"{run.name}-{label}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        print(run.name, label, scores[label]["passed"], flush=True)
    return dict(seed=config["seed"], step=meta["step"], checkpoint=fingerprint(checkpoint),
                scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(__file__).parent / "runs" / "forced-gates")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    tasks = read_jsonl(args.val)
    if any(t["split"] != "val" for t in tasks.values()):
        raise ValueError("Validation only")
    output = dict(validation=fingerprint(args.val), forced_at_inference=True, runs={})
    for run in args.runs:
        if settings(run)["fingerprints"]["val"] != output["validation"]:
            raise ValueError("Mismatched validation tasks")
        output["runs"][run.name] = probe(run, tasks, args.cache)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

