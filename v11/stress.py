"""Interventions on two related programs and out-of-distribution identifiers."""

import json
import random
import re
import string
import sys
from pathlib import Path

import torch

from adaptive import load
from check import measure
from tasks import NAMES, QUERIES, Case, test_pairs


def rename(pair, kind):
    names = list(dict.fromkeys(re.findall(r"\b[a-z]+\b", pair[0].source)))
    mapping = {
        n: (string.ascii_uppercase[i] if kind == "caps" else f"item_{i}") for i, n in enumerate(names)
    }

    def change(text):
        return re.sub(r"\b[a-z]+\b", lambda m: mapping.get(m[0], m[0]), text)

    return [Case(change(r.source), change(r.question), tuple(change(v) for v in r.path)) for r in pair]


def switch(pair):
    # Exchange two RHS references at the same depth only where this preserves definition order.
    left, right = pair
    a, b = left.path, right.path
    lines = left.source.splitlines()
    indices = {line.split()[0]: i for i, line in enumerate(lines)}
    for j in (5, 4, 6, 3, 7):
        if max(indices[a[j + 1]], indices[b[j + 1]]) < min(indices[a[j]], indices[b[j]]):
            lines[indices[a[j]]] = f"{a[j]} = {b[j + 1]}"
            lines[indices[b[j]]] = f"{b[j]} = {a[j + 1]}"
            return Case("\n".join(lines), left.question, a[: j + 1] + b[j + 1 :])
    return None


def rewrite():
    rng = random.Random(826)
    result = []
    for _ in range(128):
        a, b = rng.sample(NAMES, 2)
        x, y = rng.sample(string.digits, 2)
        code = f"{a} = {x}\n{b} = {a}\n{a} = {y}"
        result.append(
            [Case(code, QUERIES[0].format(a), (a, y)), Case(code, QUERIES[0].format(b), (b, a, x))]
        )
    return result


def stress(model, codec):
    out = {}
    base = test_pairs(4)
    for kind in ("caps", "long_names"):
        out[kind] = measure(model, codec, [rename(row, kind) for row in base])
    out["reassignment"] = measure(model, codec, rewrite())
    # Adjacent evaluations have identical digits and questions, opposing correct answers.
    interventions = []
    for pair in test_pairs(10, n=256):
        other = switch(pair)
        if other is not None:
            interventions.extend([[pair[0]], [other]])
        if len(interventions) == 256:
            break
    out["rewire"] = measure(model, codec, interventions)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    scores = {}
    for path in sys.argv[1:]:
        scores[Path(path).stem] = stress(*load(path))
    Path("stress.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False) + "\n")
