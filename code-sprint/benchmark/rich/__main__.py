"""Independent suite with branching, filtered aggregation and early returns."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from ..evaluate import evaluate
from .rules import ITEM_CHECKS, ITEM_VALUES, PAIR_CHECKS, PAIR_VALUES

VERSION = "control-flow-v1"
DEFAULT_DIR = Path(__file__).with_name("data")
FAMILIES = ("piecewise", "filtered_sum", "find")
SPLITS = ("train", "val", "test")
PAIR_PROBES = [
    (x, y) for x in (-19, -9, -4, 0, 3, 5, 8, 13) for y in (-17, -8, -3, 0, 4, 6, 9, 15)
] + [(n, n) for n in (-5, -1, 0, 1, 10)] + [(n, 2-n) for n in range(-10, 11)]
PAIR_PROBES = list(dict.fromkeys(PAIR_PROBES))
LIST_PROBES = [
    [], [0], [1], [-1], [16], [-16], [6, 6, 6], [3, -7, 0, 3],
    [17, 15, 13, 11, 9, 7, 5, 3, 1], list(range(-20, 21)), list(range(20, -21, -1)),
    [-21, -3, -4, -5, -6, -7, -8, -9, -1], [3, 3, 0, 15, -3, 7, 8, 4],
]
_probe_rng = random.Random("control-flow-probes")
for size in range(2, 20):
    LIST_PROBES.append([_probe_rng.randrange(-25, 26) for _ in range(size)])


def allowed_values(family, check_index, split):
    """No held-out predicate/transformation pair appears in another partition.

    The two list families share a partition deliberately. Both scalar branch
    values are selected from the allowed set for their predicate.
    """
    scalar = family == "piecewise"
    values = list(range(len(PAIR_VALUES if scalar else ITEM_VALUES)))
    random.Random(f"{VERSION}:{scalar}:{check_index}").shuffle(values)
    return {"train": values[:-6], "val": values[-6:-3], "test": values[-3:]}[split]


def scalar_template(style, check, yes, no):
    variants = [
        f"Write solve(x, y) for integers. If {check}, return {yes}. Otherwise return {no}.",
        f"Implement solve(x, y) on two integers. When {check}, give {yes}; otherwise give {no}.",
        f"For integers, define solve(x, y). The default is {no}. Return {yes} instead when {check}.",
        f"For two integers, solve(x, y) should return {no}, except when {check}: then return {yes}.",
    ]
    return variants[style]


def total_template(style, check, value):
    variants = [
        f"Write solve(xs) for an integer list. For each v where {check}, add {value} to a total starting at 0. Return the total.",
        f"Implement solve(xs) on a list of integers. Keep items v where {check}. Sum {value} over them, or return 0 if none.",
        f"Define solve(xs) for an integer list. Sum {value} over just those items v where {check}; the empty sum is 0.",
        f"For an integer list, solve(xs) returns the sum of {value} for items v satisfying this rule: {check}. No matches gives 0.",
    ]
    return variants[style]


def find_template(style, check, value, order, default):
    variants = [
        f"Write solve(xs) for an integer list. Find the {order} v where {check}. Return {value} for that item, or {default} if absent.",
        f"Implement solve(xs) on a list of integers. Choose the {order} item v such that {check}. Give {value} if found, else {default}.",
        f"Define solve(xs) for an integer list. Return {default} if nothing matches; otherwise return {value} for the {order} v where {check}.",
        f"For an integer list, solve(xs) defaults to {default}. If there is a match, return {value} using the {order} v for which {check}.",
    ]
    return variants[style]


def scalar_task(style, check, yes, no):
    outcomes, cases = set(), []
    for pair in PAIR_PROBES:
        decision = check(pair)
        a, b = yes(pair), no(pair)
        if a != b:
            outcomes.add(decision)
        cases.append(dict(args=list(pair), expected=a if decision else b))
    if len(outcomes) != 2:
        return None
    prompt = scalar_template(style, check.text, yes.text, no.text)
    code = (f"def solve(x, y):\n    if {check.python}:\n        return {yes.python}\n"
            f"    else:\n        return {no.python}")
    return prompt, code, cases


def list_task(rng, style, family, check, transform):
    # The oracle uses filter/map over the original list, independently of the
    # imperative for/if/return text emitted below.
    reverse = rng.choice((False, True))
    fallback = rng.randint(1, 9)
    cases, effects = [], set()
    order_matters = False
    filter_matters = False
    for xs in LIST_PROBES:
        values = list(map(transform, filter(check, xs)))
        effects.update(values)
        if family == "filtered_sum":
            expected = sum(values)
            filter_matters |= expected != sum(map(transform, xs))
        else:
            index = -1 if reverse else 0
            expected = values[index] if values else fallback
            order_matters |= bool(values and values[0] != values[-1])
            filter_matters |= bool(xs and expected != transform(xs[index]))
        cases.append(dict(args=[xs], expected=expected))
    if len(effects) < 2 or not filter_matters:
        return None
    if family == "filtered_sum":
        prompt = total_template(style, check.text, transform.text)
        code = ("def solve(xs):\n    total = 0\n    for v in xs:\n"
                f"        if {check.python}:\n            total += {transform.python}\n"
                "    return total")
    else:
        if not order_matters:
            return None
        order, sequence = ("last", "xs[::-1]") if reverse else ("first", "xs")
        prompt = find_template(style, check.text, transform.text, order, fallback)
        code = (f"def solve(xs):\n    for v in {sequence}:\n        if {check.python}:\n"
                f"            return {transform.python}\n    return {fallback}")
    return prompt, code, cases


def sample(rng, family, challenge, split):
    style = (2 if split == "val" else 3) if challenge == "pairing+wording" else rng.randrange(2)
    scalar = family == "piecewise"
    predicates, values = (PAIR_CHECKS, PAIR_VALUES) if scalar else (ITEM_CHECKS, ITEM_VALUES)
    i = rng.randrange(len(predicates))
    first, second = rng.sample(allowed_values(family, i, split), 2)
    # Remainder 1 modulo 2 is the same as nondivisibility by 2.
    minimum = 3 if predicates[i].python == "v % {} == 1" else 2
    check = predicates[i].instance(rng.randint(minimum, 9))
    transform = values[first].instance(rng.randint(2, 9))
    if scalar:
        return scalar_task(style, check, transform, values[second].instance(rng.randint(2, 9)))
    return list_task(rng, style, family, check, transform)


def generate(seed=420121, train_per_family=1536, held_per_group=64):
    if min(train_per_family, held_per_group) <= 0:
        raise ValueError("split sizes must be positive")
    data, seen = {}, set()
    rng = random.Random(seed)
    for split in SPLITS:
        rows = []
        size = train_per_family if split == "train" else held_per_group
        for family in FAMILIES:
            for challenge in (("base",) if split == "train" else ("pairing", "pairing+wording")):
                remaining = size
                for _ in range(size * 200):
                    candidate = sample(rng, family, challenge, split)
                    if candidate is None:
                        continue
                    prompt, code, cases = candidate
                    signature = tuple(c["expected"] for c in cases)
                    if len(set(signature)) == 1 or signature in seen:
                        continue
                    seen.add(signature)
                    uid = hashlib.sha256((VERSION + ":" + prompt).encode()).hexdigest()[:16]
                    rows.append(dict(id=uid, prompt=prompt, code=code, entry_point="solve", cases=cases,
                                     split=split, family=family, challenge=challenge))
                    remaining -= 1
                    if not remaining:
                        break
                if remaining:
                    raise RuntimeError(f"Shortfall: {remaining} {split} {family} {challenge}")
        rng.shuffle(rows)
        data[split] = rows
    return data


def write_dataset(out, data, seed, verify=True):
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(version=VERSION, seed=seed, splits={}, references_checked=verify)
    for split, rows in data.items():
        if verify:
            for r in rows:
                result = evaluate(r["code"], r["cases"])
                if not result["passed"]:
                    raise ValueError((r["id"], r["code"], result))
        content = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
        (out / (split + ".jsonl")).write_bytes(content.encode())
        groups = Counter(f"{row['family']}/{row['challenge']}" for row in rows)
        metadata["splits"][split] = dict(count=len(rows), groups=groups,
                                        sha256=hashlib.sha256(content.encode()).hexdigest())
    manifest = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    (out / "manifest.json").write_text(manifest, encoding="utf-8")
    print(manifest, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--seed", type=int, default=420121)
    parser.add_argument("--train-per-family", type=int, default=1536)
    parser.add_argument("--held-per-group", type=int, default=64)
    parser.add_argument("--skip-verification", action="store_true")
    args = parser.parse_args()
    data = generate(args.seed, args.train_per_family, args.held_per_group)
    write_dataset(args.out, data, args.seed, not args.skip_verification)


if __name__ == "__main__":
    main()
