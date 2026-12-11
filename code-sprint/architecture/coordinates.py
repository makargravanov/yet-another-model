"""Teacher-forced clock diagnostics. Not used to generate or select any solution."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import batch, encode_pair, fingerprint, rows
from architecture.generate import load
from architecture.train import terminal


def aggregate(samples):
    means = {k: round(statistics.mean(row[k] for row in samples), 5) for k in samples[0]}
    means["n"] = len(samples)
    means["ratio_of_means"] = round(means["target_end"] / means["source_end"], 5)
    return means


@torch.inference_mode()
def profile(run, data):
    config = json.loads((run / "config.json").read_text())
    if config["fingerprints"]["val"] != fingerprint(data):
        raise ValueError(f"{run}: not the same validation split")
    model, vocab, meta = load(run / "last.pt")
    tasks = rows(data)
    if any(row.get("split") != "val" for row in tasks):
        raise ValueError("This diagnostic is for validation only")
    gates = []
    hooks = []
    if getattr(model, "dual", False):
        hooks.append(model.policy.register_forward_hook(lambda m, x, y: gates.append(y.sigmoid())))
    groups = defaultdict(list)
    try:
        for i in range(0, len(tasks), 24):
            part = tasks[i:i + 24]
            x, y = batch([encode_pair(vocab, row) for row in part])
            _, source, target = model(x, y[:, :-1], addresses=True)
            a, b = terminal(source, x).tolist(), terminal(target, y[:, 1:]).tolist()
            if hooks:
                mask = y[:, 1:].ne(0)[..., None]
                policy = ((gates.pop() * mask).sum(1) / mask.sum(1)).tolist()
            for j, row in enumerate(part):
                sample = dict(source_end=a[j], target_end=b[j],
                              abs_log_gap=abs(math.log(b[j] / a[j])))
                if hooks:
                    sample.update(clock_gate_1=policy[j][0], clock_gate_2=policy[j][1])
                name = str(row["id"])
                task = name.split("/", 1)[0] if "/" in name else "pipeline"
                for key in ("all", "task/" + task, "challenge/" + row["challenge"]):
                    groups[key].append(sample)
    finally:
        for hook in hooks:
            hook.remove()
    return dict(model=config["model"], seed=config["seed"], step=meta["step"],
                val_sha256=config["fingerprints"]["val"], symbols=config.get("symbols", 0),
                address_loss=config.get("address_loss", 0), teacher_forced=True,
                groups={key: aggregate(samples) for key, samples in sorted(groups.items())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {path.name: profile(path, args.val) for path in args.runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for run, result in report.items():
        print(run, result["groups"]["all"])


if __name__ == "__main__":
    main()
