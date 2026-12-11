"""Questions have no target traces at inference. Reference depths here only score stopping."""

import argparse
import json
import random
from pathlib import Path

import torch

from common import QUERIES, Case, examples, rename, rewrite, switch, test_pairs
from dataset import draw
from temporal import load


def blocks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


@torch.inference_mode()
def measure(model, codec, groups, budget=24, live=False, additive=False, soft=False):
    totals = {
        "programs": len(groups),
        "questions": 0,
        "correct": 0,
        "all_correct": 0,
        "exhausted": 0,
        "reads": 0,
    }
    matching = 0
    trace = []
    for group in blocks(groups, 32):
        memory = model.store([g[0].source for g in group], live=live, additive=additive, soft=soft)
        selected = torch.tensor([i for i, g in enumerate(group) for _ in g])
        rows = [r for g in group for r in g]
        ok = [True] * len(group)
        for offset in range(0, len(rows), 64):
            batch = rows[offset : offset + 64]
            idx = selected[offset : offset + len(batch)]
            outputs, counts, halts = model.ask(
                memory.select(idx), [r.question for r in batch], budget, additive
            )
            for i, r, ids, reads, halted in zip(
                idx.tolist(), batch, outputs.tolist(), counts.tolist(), halts.tolist()
            ):
                expected = codec.encode(r.answer) + [codec.END]
                correct = ids[: len(expected)] == expected
                totals["questions"] += 1
                totals["correct"] += correct
                totals["reads"] += reads
                totals["exhausted"] += not halted
                ok[i] &= correct
                if hasattr(r, "path"):
                    matching += halted and reads == len(r.path) - 1
                if not trace or (not correct and len(trace) < 2):
                    trace.append(
                        {
                            "source": r.source,
                            "question": r.question,
                            "expected": r.answer,
                            "predicted": codec.decode(ids),
                            "reads": reads,
                            "halted": halted,
                        }
                    )
        totals["all_correct"] += sum(ok)
    if hasattr(groups[0][0], "path"):
        totals["matching_stop"] = matching
    totals["examples"] = trace
    return totals


def snapshots():
    """Each reassignment overwrites the same name after taking a fresh copy."""
    rng = random.Random(437)
    result = []
    for _ in range(64):
        key = "счётчик"
        digits = rng.sample("0123456789", 9)
        lines = [f"{key} = {digits[0]}"]
        for i in range(8):
            lines.extend([f"temp_{i} = {key}", f"{key} = {digits[i + 1]}"])
        src = "\n".join(lines)
        result.append(
            [Case(src, QUERIES[0].format(f"temp_{i}"), (f"temp_{i}", key, digits[i])) for i in range(8)]
            + [Case(src, QUERIES[0].format(key), (key, digits[-1]))]
        )
    return result


def fanout():
    result = []
    for n in (3, 12, 16, 32):
        cases = []
        for digit in "0123456789":
            src = "\n".join([f"value = {digit}"] + [f"copy_{i} = value" for i in range(n)])
            cases.append(
                [
                    Case(src, QUERIES[0].format("value"), ("value", digit)),
                    Case(src, QUERIES[0].format(f"copy_{n - 1}"), ("last", "value", digit)),
                ]
            )
        result.append((f"copies_{n}", cases))
    return result


def datasets():
    rng = random.Random(310224)
    pairs = test_pairs(4)
    deep = test_pairs(10)
    mixed = {}
    for width in (10, 16, 24):
        mixed[f"width_{width}"] = [examples(rng, width, 0, "test", branch=True) for _ in range(64)]
    mixed["mixed_depth"] = [examples(rng, 6, 10, "test", branch=True) for _ in range(32)]
    rewired = []
    for pair in test_pairs(10, n=256):
        other = switch(pair)
        if other is not None:
            rewired.extend([[pair[0]], [other]])
        if len(rewired) == 256:
            break
    return {
        "one_rewrite": rewrite(),
        "snapshots": snapshots(),
        "caps": [rename(p, "caps") for p in pairs],
        "long_names": [rename(p, "long_names") for p in pairs],
        "rewire": rewired,
        "depth_4": pairs,
        "depth_10": deep,
        "depth_10_long_names": [rename(p, "long_names") for p in deep],
        **mixed,
        "unseen_programs": [draw(rng, "test", roots=8, updates=20, novel=True) for _ in range(128)],
        **dict(fanout()),
    }


def evaluate(path, data):
    model, codec = load(path)
    out = {}
    for key, groups in data.items():
        out[key] = measure(model, codec, groups)
    for k in ("one_rewrite", "snapshots"):
        out[k + "_live"] = measure(model, codec, data[k], live=True)
        out[k + "_add"] = measure(model, codec, data[k], additive=True)
    out["depth_10_cap5"] = measure(model, codec, data["depth_10"], budget=5)
    if model.router.single:
        for k in ("mixed_depth", "snapshots", "copies_32", "unseen_programs"):
            out[k + "_soft"] = measure(model, codec, data[k], soft=True)
    print(
        path,
        [(key, row["correct"], row["questions"], row.get("matching_stop")) for key, row in out.items()],
        flush=True,
    )
    path.with_suffix(".results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    data = datasets()
    for path in p.parse_args().paths:
        evaluate(path, data)
