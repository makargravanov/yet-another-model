"""Deterministic, executable English -> small Python programs. Standard library only."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

VERSION = "pipeline-v1"
DEFAULT_DIR = Path(__file__).with_name("data")
FAMILIES = ("integer", "list")
CHALLENGES = ("composition", "wording", "literal", "depth")
# A shared set of cases makes output-vector collisions visible across all partitions.
INTEGERS = (-111, -54, -31, -19, -11, -9, -5, -3, -2, -1, 0, 1, 2, 3,
            4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 19, 21, 28, 37, 61, 93, 125)
LISTS = (
    (), (0,), (-3,), (23,), (7, -5), (1, 2, 3), (0, 0, 0, 0), (3, -2, 3, 5, 5, 9),
    (17, -8, 7, 12, 0, 22, -9, 2, -4), tuple(range(-4, 14)), tuple(range(21, -5, -1)),
    (14, -2, 10, 14, 7, -3, -7, 9, 0, 7, 8, 20, 2, 13, 18, 30, -1),
    (-17, 2, -13, -3, -9, -6, -8, -21, 0, 8, 1, -6),
    (3, 8, 7, 4, 2, 1, 6, 5, 9, 7, 1, 22, 16, -18, 0, -21, 10, 4, 11, 19, 0, 22),
)
PROBES = {"integer": INTEGERS, "list": tuple(list(xs) for xs in LISTS)}


@dataclass(frozen=True)
class Op:
    """A trusted oracle, a Python right-hand side, and two train/one held-out phrasings."""

    function: Callable
    code: str
    descriptions: tuple[str, str, str]
    lo: int = 0  # 0 = no numeric argument
    hi: int = 9


INTEGER = {
    "abs": Op(lambda x, k: abs(x), "abs(x)",
              ("take the absolute value", "take its magnitude", "make it nonnegative with absolute value")),
    "neg": Op(lambda x, k: -x, "-x",
              ("negate it", "flip the sign", "reverse its sign")),
    "add": Op(lambda x, k: x+k, "x + {}",
              ("add {}", "increase it by {}", "add {} to the value"), 1),
    "sub": Op(lambda x, k: x-k, "x - {}",
              ("subtract {}", "decrease it by {}", "take {} away"), 1),
    "rsub": Op(lambda x, k: k-x, "{} - x",
               ("subtract it from {}", "replace it with {} minus it", "take it away from {}"), 1),
    "mul": Op(lambda x, k: x*k, "x * {}",
              ("multiply by {}", "scale it by {}", "multiply the result by {}"), 2),
    "div": Op(lambda x, k: x//k, "x // {}",
              ("floor divide by {}", "divide by {} rounding down", "take the floor of division by {}"), 2),
    "mod": Op(lambda x, k: x%k, "x % {}",
              ("reduce modulo {}", "take the remainder modulo {}", "find its value mod {}"), 2),
    "min": Op(lambda x, k: min(x, k), "min(x, {})",
              ("cap it at {}", "take the smaller of it and {}", "limit it to at most {}"), 1),
    "max": Op(lambda x, k: max(x, k), "max(x, {})",
              ("raise it to at least {}", "take the larger of it and {}", "set a lower bound of {}"), 1),
}
LIST = {
    "first": Op(lambda x, k: x[:k], "x[:{}]",
                ("keep the first {} items", "take the first {} elements", "retain the leading {} items"), 1, 6),
    "last": Op(lambda x, k: x[-k:], "x[-{}:]",
               ("keep the last {} items", "take the last {} elements", "retain the final {} items"), 1, 6),
    "drop": Op(lambda x, k: x[k:], "x[{}:]",
               ("drop the first {} items", "skip the first {} elements", "remove {} items from the start"), 1, 6),
    "trim": Op(lambda x, k: x[:-k], "x[:-{}]",
               ("drop the last {} items", "discard the last {} elements", "remove {} items from the end"), 1, 6),
    "stride": Op(lambda x, k: x[::k], "x[::{}]",
                 ("use stride {} starting at index zero", "take indices divisible by {}",
                  "keep index zero and step by {}"), 2, 4),
    "reverse": Op(lambda x, k: list(reversed(x)), "x[::-1]",
                  ("reverse the order", "reverse the list", "read it backwards")),
    "sort": Op(lambda x, k: sorted(x), "sorted(x)",
               ("sort ascending", "sort from low to high", "put the items in ascending order")),
    "above": Op(lambda x, k: [n for n in x if n > k], "[v for v in x if v > {}]",
                ("keep only values above {}", "keep items greater than {}", "discard values at most {}"), 1),
    "shift": Op(lambda x, k: [n+k for n in x], "[v + {} for v in x]",
                ("add {} to each item", "increase each number by {}", "add {} to all values"), 1),
    "scale": Op(lambda x, k: [n*k for n in x], "[v * {} for v in x]",
                ("multiply each item by {}", "scale all numbers by {}", "multiply all values by {}"), 2),
    "magnitudes": Op(lambda x, k: list(map(abs, x)), "[abs(v) for v in x]",
                     ("take absolute values", "replace each item with its magnitude", "make each value absolute")),
}
OPS = {"integer": INTEGER, "list": LIST}
FINISH = {
    "result": Op(lambda x, k: x, "x", ("Return the result.", "Return it.", "Give back the result.")),
    "total": Op(lambda x, k: sum(x), "sum(x)", ("Return the sum.", "Return the total.", "Sum the remaining values.")),
    "size": Op(lambda x, k: len(x), "len(x)", ("Return the length.", "Count the remaining items.", "Return the item count.")),
}
# Selected directed transitions cannot occur in train, nor in the opposite partition.
HELD_OUT = {
    "integer": {
        "val": {("abs", "div"), ("min", "neg"), ("sub", "mul"), ("max", "mod")},
        "test": {("abs", "mod"), ("div", "neg"), ("add", "mul"), ("min", "rsub")},
    },
    "list": {
        "val": {("first", "sort"), ("reverse", "drop"), ("shift", "above"), ("scale", "last")},
        "test": {("sort", "last"), ("trim", "reverse"), ("above", "shift"), ("first", "scale")},
    },
}

def group(family, kinds, finish):
    """Split at program-template level, ignoring all numeric arguments and wording."""
    pairs = set(zip(kinds, kinds[1:]))
    hits = [s for s, held in HELD_OUT[family].items() if pairs & held]
    if hits:
        return (hits[0], "composition") if len(hits) == 1 and len(kinds) <= 4 else None
    key = ":".join([family, *kinds, finish])
    slot = hashlib.sha256(key.encode()).digest()[0] % 10
    if len(kinds) > 4:
        return ("val" if slot < 5 else "test", "depth")
    if slot < 6:
        return ("train", "base")
    return ("val" if slot < 8 else "test", "literal" if slot % 2 else "wording")


def run_reference(family, steps, finish):
    """Expected values via small trusted functions; generated text is never run."""
    outputs = []
    for initial in PROBES[family]:
        value = initial
        for op, number in steps:
            value = OPS[family][op].function(value, number)
        outputs.append(FINISH[finish].function(value, 0))
    return outputs


def render(rng, family, steps, finish, challenge):
    wording = challenge == "wording"
    choice = lambda: 2 if wording else rng.randrange(2)
    kind = "an integer" if family == "integer" else "a list of integers"
    clauses = []
    code = ["def solve(x):"]
    for name, number in steps:
        operation = OPS[family][name]
        clauses.append(operation.descriptions[choice()].format(number))
        code.append("    x = " + operation.code.format(number))
    code.append("    return " + FINISH[finish].code)
    if wording:
        prompt = f"Given {kind}, define solve(x) as follows: " + "; next, ".join(clauses)
    elif rng.randrange(2):
        prompt = f"Write solve(x) for {kind}: " + ", then ".join(clauses)
    else:
        clauses[0] = clauses[0].capitalize()
        prompt = f"Implement solve(x) on {kind}. " + ". Then ".join(clauses)
    prompt += ". " + FINISH[finish].descriptions[choice()]
    return prompt, "\n".join(code)


def sample_steps(rng, family, split, challenge):
    depth = rng.choice((5, 6) if challenge == "depth" else (2, 3, 3, 4))
    pool = OPS[family]
    kinds = rng.choices(tuple(pool), k=depth)
    if challenge == "composition":
        i = rng.randrange(depth - 1)
        kinds[i:i+2] = rng.choice(sorted(HELD_OUT[family][split]))
    if any(a == b for a, b in zip(kinds, kinds[1:])):
        return None
    finish = "result" if family == "integer" else rng.choice(("result", "result", "total", "size"))
    if group(family, kinds, finish) != (split, challenge):
        return None
    steps = [(k, rng.randint(pool[k].lo, pool[k].hi) if pool[k].lo else None) for k in kinds]
    if challenge == "literal":
        eligible = [i for i, k in enumerate(kinds) if pool[k].lo and pool[k].hi == 9]
        if not eligible:
            return None
        i = rng.choice(eligible)
        steps[i] = (kinds[i], rng.randint(10, 14) if split == "val" else rng.randint(15, 19))
    return steps, finish


def make_partition(rng, split, family, challenge, count, seen):
    rows = []
    for _ in range(500 * count):
        sample = sample_steps(rng, family, split, challenge)
        if not sample:
            continue
        steps, finish = sample
        out = run_reference(family, steps, finish)
        if out == list(PROBES[family]) or all(v == out[0] for v in out):
            continue
        signature = tuple(tuple(v) if type(v) is list else v for v in out)
        if signature in seen:
            continue
        # Reject steps that do not change a single observed result.
        if any(run_reference(family, steps[:i] + steps[i+1:], finish) == out
               for i in range(len(steps))):
            continue
        seen.add(signature)
        prompt, code = render(rng, family, steps, finish, challenge)
        uid = hashlib.sha256((VERSION + ":" + prompt).encode()).hexdigest()[:16]
        rows.append(dict(id=uid, prompt=prompt, code=code, entry_point="solve", family=family,
                         challenge=challenge, depth=len(steps), split=split,
                         cases=[dict(args=[x], expected=y) for x, y in zip(PROBES[family], out)]))
        if len(rows) == count:
            return rows
    raise RuntimeError(f"Only {len(rows)}/{count} {split} {family} {challenge} tasks after rejection.")


def generate(seed=20261211, train_per_family=2048, held_per_group=48):
    if min(train_per_family, held_per_group) <= 0:
        raise ValueError("split sizes must be positive")
    rng = random.Random(seed)
    seen = set()
    data = {}
    for split in ("train", "val", "test"):
        rows = []
        for family in FAMILIES:
            for challenge in (("base",) if split == "train" else CHALLENGES):
                n = train_per_family if split == "train" else held_per_group
                rows.extend(make_partition(rng, split, family, challenge, n, seen))
        rng.shuffle(rows)
        data[split] = rows
    return data


def write_dataset(out, data, seed):
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(version=VERSION, seed=seed, splits={})
    for split, rows in data.items():
        path = out / (split + ".jsonl")
        content = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
        path.write_bytes(content.encode())
        groups = Counter(f"{row['family']}/{row['challenge']}" for row in rows)
        metadata["splits"][split] = dict(count=len(rows), groups=groups,
                                        sha256=hashlib.sha256(content.encode()).hexdigest())
    manifest = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    (out / "manifest.json").write_text(manifest, encoding="utf-8")
    print(manifest, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--train-per-family", type=int, default=2048)
    parser.add_argument("--held-per-group", type=int, default=48)
    opts = parser.parse_args()
    write_dataset(opts.out, generate(opts.seed, opts.train_per_family, opts.held_per_group), opts.seed)


if __name__ == "__main__":
    main()
