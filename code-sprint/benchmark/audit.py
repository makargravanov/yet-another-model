"""Verify pipeline dataset isolation and test predictions on fresh probes."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .evaluate import individual, metrics, read_jsonl
from .generate import DEFAULT_DIR, FINISH, OPS, PROBES, group


def require(test, reason):
    if not test:
        raise ValueError(reason)


def decode(row):
    """Recognize only canonical reference lines. This is not a prediction parser."""
    family = row["family"]
    lines = row["code"].splitlines()
    require(lines[0] == "def solve(x):", "unexpected reference header")
    operations = {op.code: name for name, op in OPS[family].items()}
    finishers = {"    return " + op.code: name for name, op in FINISH.items()}
    steps = []
    for line in lines[1:-1]:
        require(line.startswith("    x = "), f"unexpected statement: {line}")
        expr = line[len("    x = "):]
        if expr in operations:
            steps.append((operations[expr], None))
        else:
            template = re.sub(r"\d+", "{}", expr)
            require(template in operations, f"unknown expression: {expr}")
            number = int(re.search(r"\d+", expr).group())
            steps.append((operations[template], number))
    return steps, finishers[lines[-1]]


def fresh_probes(family, seed, uid, count):
    rng = random.Random(f"{seed}:{uid}")
    probes = []
    for i in range(count):
        if family == "integer":
            x = rng.randint(-200, 200) if i % 2 else rng.randint(-100000, 100000)
        else:
            x = [rng.randint(-50, 50) for _ in range(rng.randint(1, 48))]
            if i % 3 == 0:
                x.sort(reverse=(i % 2 == 0))
        probes.append(x)
    return probes


def with_fresh_cases(row, seed, count):
    steps, finish = decode(row)
    family = row["family"]
    cases = row["cases"].copy()
    for x in fresh_probes(family, seed, row["id"], count):
        y = x
        for op, number in steps:
            y = OPS[family][op].function(y, number)
        cases.append(dict(args=[x], expected=FINISH[finish].function(y, 0)))
    return dict(row, cases=cases)


def controls(tasks):
    """Both incorrect baselines are valid Python and should always fail."""
    by_family = defaultdict(list)
    for row in tasks.values():
        by_family[row["family"]].append(row)
    shifted = {}
    ablated = {}
    for family_rows in by_family.values():
        for i, row in enumerate(family_rows):
            shifted[row["id"]] = family_rows[(i + 1) % len(family_rows)]
            lines = row["code"].splitlines()
            ablated[row["id"]] = {"code": "\n".join(lines[:1] + lines[2:])}
    counts = {}
    for key, candidates in (("reference", tasks), ("rotated", shifted), ("drop_first", ablated)):
        results = list(individual(tasks, candidates))
        require(all(r["status"] in {"pass", "wrong"} for r in results), f"{key} nonfunctional")
        counts[key] = sum(r["passed"] for r in results)
    require(counts == {"reference": len(tasks), "rotated": 0, "drop_first": 0}, str(counts))
    return counts


def audit(data):
    ids, prompts, outputs, owners = set(), set(), set(), {}
    report = {}
    for split, tasks in data.items():
        skeletons = set()
        for uid, row in tasks.items():
            family, challenge = row["family"], row["challenge"]
            require(row["split"] == split and uid not in ids, f"invalid ID/split {uid}")
            ids.add(uid)
            require(row["prompt"] not in prompts, f"repeated prompt at {uid}")
            prompts.add(row["prompt"])
            steps, finish = decode(row)
            kinds = tuple(name for name, _ in steps)
            require(group(family, kinds, finish) == (split, challenge), f"misassigned skeleton at {uid}")
            skeleton = (family, kinds, finish)
            require(owners.setdefault(skeleton, split) == split, f"cross-split template at {uid}")
            skeletons.add(skeleton)
            require(len(steps) == row["depth"] and (len(steps) > 4) == (challenge == "depth"),
                    f"incorrect depth at {uid}")
            big = [k for _, k in steps if k and k >= 10]
            if challenge == "literal":
                bounds = range(10, 15) if split == "val" else range(15, 20)
                require(len(big) == 1 and big[0] in bounds, f"wrong literal band at {uid}")
            else:
                require(not big, f"unexpected literal at {uid}")
            require(row["prompt"].startswith("Given ") == (challenge == "wording"),
                    f"wrong wording at {uid}")
            inputs = tuple(case["args"][0] for case in row["cases"])
            require(inputs == PROBES[family], f"unexpected probe set at {uid}")
            signature = json.dumps([case["expected"] for case in row["cases"]])
            require(signature not in outputs, f"duplicate functional probe signature at {uid}")
            outputs.add(signature)
        report[split] = dict(tasks=len(tasks), skeletons=len(skeletons), passing=controls(tasks))
    return report


def load_all(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    data = {}
    for split in ("train", "val", "test"):
        path = directory / (split + ".jsonl")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == manifest["splits"][split]["sha256"], f"file changed: {path}")
        data[split] = read_jsonl(path)
        require(len(data[split]) == manifest["splits"][split]["count"], f"count mismatch: {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--predictions", type=Path, help="stress-test these predictions on extra cases")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seed", type=int, default=918273)
    parser.add_argument("--extra", type=int, default=32)
    args = parser.parse_args()
    if args.predictions:
        require(1 <= args.extra <= 96, "provide 1 to 96 extra probes")
        tasks = read_jsonl(args.data / (args.split + ".jsonl"))
        extended = {k: with_fresh_cases(r, args.seed, args.extra) for k, r in tasks.items()}
        predictions = read_jsonl(args.predictions)
        standard = metrics(list(individual(tasks, predictions)))
        stress = metrics(list(individual(extended, predictions)))
        report = dict(split=args.split, seed=args.seed, extra=args.extra,
                      standard_passed=standard["passed"], augmented=stress)
    else:
        report = audit(load_all(args.data))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
