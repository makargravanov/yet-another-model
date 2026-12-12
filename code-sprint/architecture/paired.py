"""Cross-seed paired validation, with repairs excluded as a separate view."""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint
from architecture.mixed_report import describe_run, settings
from architecture.repair_probe import pairs
from benchmark.evaluate import read_jsonl

SEEDS = (17, 83)
MODELS = ("dual", "rotary", "rclock")


def compare(group, candidate, baseline):
    left = candidate.intersection(group)
    right = baseline.intersection(group)
    return dict(n=len(group), dual=len(left), baseline=len(right), dual_only=len(left - right),
                baseline_only=len(right - left), both=len(left & right), neither=len(group - left - right))


def cross_seed(group, scores):
    report = {}
    for baseline in MODELS[1:]:
        dual = [scores[seed, "dual"] for seed in SEEDS]
        control = [scores[seed, baseline] for seed in SEEDS]
        report[baseline] = {
            "by_seed": {str(seed): compare(group, a, b) for seed, a, b in zip(SEEDS, dual, control)},
            "dual_wins_same_ids_both_seeds": len(group & (dual[0] - control[0]) & (dual[1] - control[1])),
            "baseline_wins_same_ids_both_seeds": len(group & (control[0] - dual[0]) & (control[1] - dual[1])),
        }
    return report


def analyze(tasks, digest, runs):
    shared = None
    scores = {}
    budgets = {}
    for run in runs:
        config = settings(run)
        seed = config.pop("seed")
        record, details = describe_run(run, tasks)
        name = record["model"]
        if seed not in SEEDS or name not in MODELS or (seed, name) in scores:
            raise ValueError(f"{run}: unknown or duplicate run")
        if config["fingerprints"]["val"] != digest or record["address_loss"]:
            raise ValueError(f"{run}: a different data split or extra supervision")
        if shared is None:
            shared = config
        if config != shared:
            raise ValueError(f"{run}: unmatched conditions")
        budget = (record["examples"], record["target_tokens"], record["generation_cap"])
        if budgets.setdefault(seed, budget) != budget:
            raise ValueError(f"{run}: unmatched budget")
        scores[seed, name] = {uid for uid, result in details.items() if result["passed"]}
    if len(scores) != len(SEEDS) * len(MODELS):
        raise ValueError("Missing runs")
    repairs = {r for r, _ in pairs(tasks)}
    if not repairs:
        raise ValueError("No matching repairs")
    groups = dict(all=set(tasks), without_repair=set(tasks) - repairs, repair_only=repairs,
                  wording={uid for uid, row in tasks.items() if "wording" in row["challenge"]},
                  synthesis_depth={uid for uid, row in tasks.items()
                                   if row["suite"] == "synthesis" and row["challenge"] == "depth"},
                  control_flow={uid for uid, row in tasks.items() if row["suite"] == "control_flow"})
    return dict(split="mixed validation, not test", settings=shared, seeds=SEEDS,
                comparisons={label: cross_seed(group, scores) for label, group in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    tasks = read_jsonl(args.val)
    if any(row.get("split") != "val" for row in tasks.values()):
        raise ValueError("Validation only")
    report = analyze(tasks, fingerprint(args.val), args.runs)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
