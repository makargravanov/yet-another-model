"""Measure exact greedy responses, actual read counts and counterfactual depth limits."""

import argparse
import json
from contextlib import chdir

import torch

from adaptive import MAX_READS, ROOT, initialize, load

# isort: split
from compositions import rollout
from corpus import books
from evaluate import blocks, summarize
from memory import OLD, State
from mixed import labeled
from torch.nn import functional as F

from dataset import eval_sets

MODES = ("original", "adaptive", "fixed", "free", "force1", "force2", "force3", "cap2")
DEST = ROOT / "results"


def create(mode, seed):
    if mode == "original":
        net, alpha = initialize(seed, "fixed")
        return net.eval(), alpha
    if mode not in MODES:
        raise ValueError(mode)
    trained = mode if mode in ("fixed", "free") else "adaptive"
    net, alpha = load(ROOT / f"{trained}-{seed}.pt")
    if mode.startswith("force"):
        net.force = int(mode[-1])
    elif mode == "cap2":
        net.limit = 2
    return net, alpha


def spectrum(hist):
    hist = hist.tolist()
    return {"counts": hist, "mean": round(sum((i + 1) * v for i, v in enumerate(hist)) / sum(hist), 6)}


def count(x):
    return torch.bincount(x.flatten(), minlength=MAX_READS + 1)[1:]


@torch.inference_mode()
def assess(net, alpha, groups):
    hits = []
    hist = {
        key: torch.zeros(MAX_READS, dtype=torch.long) for key in ("all", "prompt", "target", "first")
    }
    if groups[0][0][1].startswith("print("):
        hist["identifier"] = torch.zeros(MAX_READS, dtype=torch.long)
    for start in range(0, len(groups), 32):
        part = groups[start : start + 32]
        x, y = labeled(alpha, part)
        trace = {}
        pred = net.scan(x, State(), trace=trace)
        success = (pred.argmax(-1).eq(y) | y.eq(-100)).all(-1)
        hits.extend(success.tolist())
        depth = trace["depth"]
        target = y.ne(-100)
        first = target.long().argmax(-1)
        rows = torch.arange(len(x))
        hist["all"] += count(depth[x.ne(0)])
        hist["prompt"] += count(depth[torch.arange(x.size(1))[None, :] <= first[:, None]])
        hist["target"] += count(depth[target])
        hist["first"] += count(depth[rows, first])
        if "identifier" in hist:
            # The queried name in print(x) is two characters before the final newline.
            hist["identifier"] += count(depth[rows, first - 2])
    size = len(groups[0])
    correct = sum(hits)
    joint = sum(all(hits[i : i + size]) for i in range(0, len(hits), size))
    return {
        "correct": correct,
        "total": len(hits),
        "joint": joint,
        "groups": len(groups),
        "reads": {k: spectrum(v) for k, v in hist.items()},
        "outcomes": "".join("1" if hit else "0" for hit in hits),
    }


@torch.inference_mode()
def prose(net, alpha):
    with chdir(OLD):
        texts = books("test")
    loss = hits = n = 0
    hist = torch.zeros(MAX_READS, dtype=torch.long)
    for text in texts.values():
        for seq in blocks(torch.tensor(alpha.encode(text))):
            trace = {}
            gold = seq[:, 1:].flatten()
            logits = net.scan(seq[:, :-1], State(), trace=trace).flatten(0, 1)
            loss += F.cross_entropy(logits, gold, reduction="sum").item()
            hits += int(logits.argmax(-1).eq(gold).sum())
            hist += count(trace["depth"])
            n += gold.numel()
    assert n == int(hist.sum()) == sum(len(t) - 1 for t in texts.values())
    return {**summarize(loss, hits, n), "reads": spectrum(hist)}


def evaluate(mode, seed, sets):
    net, alpha = create(mode, seed)
    results = {}
    for name, groups in sets.items():
        results[name] = assess(net, alpha, groups)
    print(
        seed,
        mode,
        {k: (r["correct"], round(r["reads"]["all"]["mean"], 2)) for k, r in results.items()},
        flush=True,
    )
    report = {"seed": seed, "mode": mode, "tasks": results}
    if mode in ("adaptive", "fixed", "free"):
        rows = [g[0] for g in sets["write_novel"]]
        outputs = []
        for start in range(0, len(rows), 64):
            part = rows[start : start + 64]
            generated = rollout(net, alpha, [row[0] for row in part])
            for (prompt, _, answer), output in zip(part, generated, strict=True):
                outputs.append(
                    {"prompt": prompt, "greedy": output, "expected": answer, "correct": answer == output}
                )
        assert (
            "".join("1" if row["correct"] else "0" for row in outputs)
            == results["write_novel"]["outcomes"]
        )
        report["greedy"] = outputs
        report["prose"] = prose(net, alpha)
    DEST.mkdir(exist_ok=True)
    (DEST / f"{mode}-{seed}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode", choices=MODES, nargs="+", default=MODES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    task_sets = eval_sets()
    for seed in [args.seed] if args.seed else (17, 83):
        for mode in args.mode:
            evaluate(mode, seed, task_sets)
