"""Measure exact continuation through the target newline, including every space."""

import argparse
import itertools
import json
import random
from pathlib import Path

import torch

from generate import Session
from learn import load
from mixed import FUNCS, NAMES, OPS, examples, function_example, labeled, split
from networks import GraphLM


def test_groups():
    rng = random.Random(8471)
    groups = {}
    for task in ("story", "code"):
        for width in (2, 3):
            groups[f"{task}_{width}"] = examples(rng, task, 128, "test", width)
    groups["write_known"] = []
    groups["write_novel"] = []
    for name, arg, i, j in itertools.product(FUNCS, NAMES, range(len(OPS)), range(len(OPS))):
        row = function_example(name, arg, i, j)
        if split(row[2]) == "test":
            key = "write_novel" if (i + 1) % len(OPS) == j else "write_known"
            groups[key].append([row])
    return groups


@torch.inference_mode()
def measure(model, alpha, groups, cut=False):
    width = len(groups[0])
    options = {"links": False} if cut else {}
    matches = []
    for offset in range(0, len(groups), 24):
        x, y = labeled(alpha, groups[offset : offset + 24])
        predicted = model(x, **options).argmax(-1)
        # Exact agreement with every target conditional on its unmodified prefix
        # is equivalent to exact agreement with a free-running greedy continuation.
        matches.extend((predicted.eq(y) | y.eq(-100)).all(1).tolist())
    grouped = sum(all(matches[i : i + width]) for i in range(0, len(matches), width))
    stats = {
        "correct": sum(matches),
        "total": len(matches),
        "all_correct": grouped,
        "groups": len(groups),
    }
    positions = [0]
    if not all(matches):
        positions.append(matches.index(False))
    samples = []
    for i in sorted(set(positions)):
        facts, query, answer = groups[i // width][i % width]
        session = Session(model, alpha, links=not cut)
        session.feed(facts)
        session.feed(query)
        emitted = session.generate(len(answer), temp=0)
        assert (emitted == answer) == matches[i], (facts, query, answer, emitted)
        samples.append({"input": facts, "append": query, "expected": answer, "greedy": emitted})
    return dict(**stats, samples=samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    sets = test_groups()
    for path in p.parse_args().paths:
        model, alpha = load(path)
        out = {}
        for cut in [False, True] if isinstance(model, GraphLM) else [False]:
            name = "cut_edges" if cut else "full"
            out[name] = {k: measure(model, alpha, g, cut) for k, g in sets.items()}
            print(
                path.stem,
                name,
                {k: (s["correct"], s["total"], s["all_correct"]) for k, s in out[name].items()},
                flush=True,
            )
        path.with_suffix(".tasks.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
