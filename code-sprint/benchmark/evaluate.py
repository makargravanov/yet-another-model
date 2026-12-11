"""Score one unmodified candidate per task using the bounded Python interpreter."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .guard import Interpreter, Limit, Rejected, bounded, prepare


def same_value(left, right):
    """Treat 1, True and 1.0 as distinct answers, including inside lists."""
    if type(left) is not type(right):
        return False
    if type(left) in (list, tuple):
        return len(left) == len(right) and all(same_value(a, b) for a, b in zip(left, right))
    return left == right


def evaluate(code: str, cases: list[dict], entry_point: str = "solve") -> dict:
    """Return a pass only when every nonempty test case passes. No code repair."""
    if type(cases) is not list or not 1 <= len(cases) <= 128:
        raise ValueError("Provide 1 to 128 cases for a task.")
    result = dict(passed=False, n_passed=0, n_cases=len(cases), syntax_valid=False, supported=False)
    try:
        fn = prepare(code, entry_point)
    except Limit:
        return dict(result, status="limit")
    except Rejected:
        return dict(result, syntax_valid=True, status="unsupported")
    except (SyntaxError, ValueError, RecursionError, OverflowError, TypeError):
        return dict(result, status="syntax")
    result.update(syntax_valid=True, supported=True)
    for case in cases:
        args, expected = case["args"], bounded(case["expected"])
        try:
            actual = Interpreter(fn, args).run()
        except (Limit, RecursionError):
            return dict(result, status="limit")
        except Rejected:
            return dict(result, status="rejected")
        except (ArithmeticError, LookupError, TypeError, ValueError):
            return dict(result, status="runtime")
        if same_value(actual, expected):
            result["n_passed"] += 1
    ok = result["n_passed"] == len(cases)
    return dict(result, passed=ok, status="pass" if ok else "wrong")


def read_jsonl(path):
    records = {}
    with Path(path).open(encoding="utf-8") as file:
        for i, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if type(row["id"]) not in (int, str) or row["id"] in records:
                raise ValueError(f"{path}:{i}: invalid or duplicate id")
            records[row["id"]] = row
    return records


def individual(tasks, predictions):
    extra = predictions.keys() - tasks.keys()
    if extra:
        raise ValueError(f"{len(extra)} predictions with unknown task IDs")
    if not tasks:
        raise ValueError("Empty evaluation split")
    for uid, task in tasks.items():
        pred = predictions.get(uid)
        if pred is None:
            result = dict(passed=False, status="missing", syntax_valid=False, supported=False,
                          n_passed=0, n_cases=len(task["cases"]))
        else:
            if type(pred.get("code")) is not str:
                raise ValueError(f"{uid}: code must be a string")
            result = evaluate(pred["code"], task["cases"], task.get("entry_point", "solve"))
        yield dict(result, id=uid, family=task.get("family", "other"),
                   challenge=task.get("challenge", "other"),
                   exact=pred is not None and "code" in task and pred["code"].rstrip() == task["code"].rstrip())


def summarize(scores):
    count = len(scores)
    passed = sum(s["passed"] for s in scores)
    return dict(n=count, passed=passed, pass_at_1=passed / count,
                exact_match=sum(s["exact"] for s in scores) / count,
                syntax_rate=sum(s["syntax_valid"] for s in scores) / count,
                supported_rate=sum(s["supported"] for s in scores) / count,
                statuses=dict(Counter(s["status"] for s in scores)))


def metrics(scores):
    report = summarize(scores)
    for field in ("family", "challenge"):
        grouped = defaultdict(list)
        for score in scores:
            grouped[score[field]].append(score)
        report["by_" + field] = {k: summarize(v) for k, v in grouped.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, help="write the aggregate report as JSON")
    parser.add_argument("--details", type=Path, help="write individual outcomes as JSONL")
    args = parser.parse_args()
    scores = list(individual(read_jsonl(args.tasks), read_jsonl(args.predictions)))
    report = json.dumps(metrics(scores), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    if args.details:
        args.details.write_text("".join(json.dumps(s) + "\n" for s in scores), encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
