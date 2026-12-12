"""Fresh non-parallel histories with four origins and repeated overwrites, without fitting."""

import argparse
import json
import random
from pathlib import Path

import torch

from bench17 import summarize
from objects import ROOT, load, load_stop
from session17 import Session

# isort: split
from bench16 import encode


def histories(seed=130271, n=128):
    rng = random.Random(seed)
    groups = []
    depths = []
    for _ in range(n):
        while True:
            names = [f"rec_{c}_id" for c in rng.sample("abcdefghijklmnopqrstuvwxyz", 12)]
            lines = []
            current = {}
            for name, digit in zip(names[:4], rng.sample("0123456789", 4), strict=True):
                lines.append((name, digit))
                current[name] = (digit, 0)
            for name in names[4:] + rng.sample(names, 8):
                src = rng.choice([s for s in current if s != name])
                value, d = current[src]
                current[name] = (value, d + 1)
                lines.append((name, src))
            # Ask about several outcomes. Require a real chain beyond the training range.
            if len({v for v, _ in current.values()}) >= 3 and max(d for _, d in current.values()) >= 4:
                break
        chosen = [max(names, key=lambda name: current[name][1])]
        chosen += rng.sample([key for key in names if key != chosen[0]], 3)
        text = "".join(f"{a} = {b}\n" for a, b in lines)
        groups.append([(text, f"print({q})\n", current[q][0] + "\n") for q in chosen])
        depths.extend(current[q][1] for q in chosen)
    return groups, depths


@torch.inference_mode()
def run(path, groups, depths):
    net = load(path)
    stopper = load_stop(path)
    predictions = {k: [] for k in ("four", "sixteen", "auto")}
    decisions = []
    caps = 0
    for start in range(0, len(groups), 32):
        chunk = groups[start : start + 32]
        prefix = Session(net)
        prefix.ingest(encode(net.alpha, [g[0][0] for g in chunk]))
        for mode, outputs in predictions.items():
            out = []
            times = []
            for j in range(4):
                s = prefix.fork()
                s.ingest(encode(net.alpha, [g[j][1] for g in chunk]))
                pieces = []
                for pos in range(2):
                    if mode != "auto":
                        s.think(4 if mode == "four" else 16)
                    else:
                        steps, limit = s.settle(stopper)
                        if pos == 0:
                            times.append(steps)
                            caps += int(limit.sum())
                    ids = s.probabilities().argmax(-1)
                    pieces.append(ids)
                    s.ingest(ids[:, None])
                out.append(torch.stack(pieces, 1))
            outputs.extend(net.alpha.decode(row) for row in torch.stack(out, 1).reshape(-1, 2).tolist())
            if times:
                decisions.extend(torch.stack(times, 1).flatten().tolist())
    rows = [row for g in groups for row in g]
    stats = {k: summarize(rows, v, 4) for k, v in predictions.items()}
    stats["by_depth"] = {}
    for d in sorted(set(depths)):
        sub = [i for i, x in enumerate(depths) if x == d]
        stats["by_depth"][str(d)] = {
            "n": len(sub),
            "steps": sum(decisions[i] for i in sub) / len(sub),
            **{k: sum(pred[i] == rows[i][2] for i in sub) for k, pred in predictions.items()},
        }
    stats["capped"] = caps
    stats["mean_steps"] = sum(decisions) / len(decisions)
    print(path, stats["auto"]["hits"], stats["four"]["hits"], stats["by_depth"], flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / (path.stem + ".transfer.json")).write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    data, levels = histories()
    for path in p.parse_args().paths:
        run(path, data, levels)
