"""Independent partition checks and extra-probe stress test for control-flow rows."""
from __future__ import annotations

import argparse
import ast
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..audit import load_all, require
from ..evaluate import evaluate, individual, metrics, read_jsonl
from .__main__ import DEFAULT_DIR, LIST_PROBES, PAIR_PROBES
from .rules import ITEM_CHECKS, ITEM_VALUES, PAIR_CHECKS, PAIR_VALUES, Term


def index(rules):
    result = {}
    for i, rule in enumerate(rules):
        for k in range(2, 10):
            term = rule.instance(k)
            key = ast.dump(ast.parse(term.python, mode="eval").body)
            require(key not in result or result[key][0] == i, "ambiguous operation")
            result[key] = (i, term)
    return result


CHECKS = {True: index(PAIR_CHECKS), False: index(ITEM_CHECKS)}
VALUES = {True: index(PAIR_VALUES), False: index(ITEM_VALUES)}


@dataclass
class Recovered:
    family: str
    check: Term
    yes: Term
    pairs: tuple
    no: Term | None = None
    reverse: bool = False
    fallback: int | None = None

    def expected(self, args):
        if self.family == "piecewise":
            return self.yes(args) if self.check(args) else self.no(args)
        matches = [v for v in args[0] if self.check(v)]
        if self.family == "filtered_sum":
            return sum(self.yes(v) for v in matches)
        return self.yes(matches[-1 if self.reverse else 0]) if matches else self.fallback


def recover(row):
    """Recover only a canonical task's operation IDs, never a model's prediction."""
    fn = ast.parse(row["code"]).body[0]
    family = row["family"]
    scalar = family == "piecewise"
    if scalar:
        branch = fn.body[0]
    else:
        loop = next(n for n in fn.body if isinstance(n, ast.For))
        branch = loop.body[0]
    i, check = CHECKS[scalar][ast.dump(branch.test)]
    j, yes = VALUES[scalar][ast.dump(branch.body[0].value)]
    domain = "pair" if scalar else "item"
    pairs = ((domain, i, j),)
    if scalar:
        k, no = VALUES[scalar][ast.dump(branch.orelse[0].value)]
        rec = Recovered(family, check, yes, pairs + ((domain, i, k),), no=no)
    elif family == "find":
        rec = Recovered(family, check, yes, pairs, reverse=isinstance(loop.iter, ast.Subscript),
                        fallback=fn.body[-1].value.value)
    else:
        rec = Recovered(family, check, yes, pairs)
    branch.test = ast.Constant(True)
    return rec, ast.unparse(fn)


def with_fresh_cases(row, seed, count):
    rec, _ = recover(row)
    rng = random.Random(f"{seed}:{row['id']}")
    cases = row["cases"].copy()
    for i in range(count):
        bound = 15 if i % 2 else 1000
        if rec.family == "piecewise":
            args = [rng.randint(-bound, bound), rng.randint(-bound, bound)]
        else:
            args = [[rng.randint(-bound, bound) for _ in range(rng.randint(0, 40))]]
        cases.append(dict(args=args, expected=rec.expected(args)))
    return dict(row, cases=cases)


def audit(data):
    ids, prompts, outputs, owners = set(), set(), set(), {}
    report = {}
    for split, tasks in data.items():
        pairs, counts = set(), Counter()
        for uid, row in tasks.items():
            require(row["split"] == split and uid not in ids, f"invalid ID/split {uid}")
            ids.add(uid)
            require(row["prompt"] not in prompts, f"repeated prompt at {uid}")
            prompts.add(row["prompt"])
            rec, no_filter = recover(row)
            for pair in rec.pairs:
                require(owners.setdefault(pair, split) == split, f"cross-split pairing at {uid}")
                pairs.add(pair)
            probes = PAIR_PROBES if rec.family == "piecewise" else LIST_PROBES
            expected_args = [list(p) if rec.family == "piecewise" else [p] for p in probes]
            require(expected_args == [case["args"] for case in row["cases"]], f"wrong probes at {uid}")
            signature = tuple(c["expected"] for c in row["cases"])
            require(signature not in outputs, f"duplicate functional probe signature at {uid}")
            outputs.add(signature)
            require(signature == tuple(rec.expected(args) for args in expected_args), f"oracle mismatch {uid}")
            correct = evaluate(row["code"], row["cases"])["status"]
            ablated = evaluate(no_filter, row["cases"])["status"]
            require(correct == "pass" and ablated == "wrong", f"control failure for {uid}")
            counts["reference"] += int(correct == "pass")
            counts["condition_forced_true"] += int(ablated == "pass")
        report[split] = dict(tasks=len(tasks), predicate_value_pairs=len(pairs), passing=counts)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seed", type=int, default=918273)
    parser.add_argument("--extra", type=int, default=32)
    args = parser.parse_args()
    if args.predictions:
        require(1 <= args.extra <= 42, "provide 1 to 42 extra probes")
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
