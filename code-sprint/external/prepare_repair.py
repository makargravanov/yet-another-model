"""Derive English code-repair prompts with one behavior-changing mutation.

Uses the same held-out split and guarded behavioral checks as code generation.
The test cases do not appear in the repair prompt. Do not mix derived splits.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

SWAPS = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add,
    ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Lt: ast.LtE, ast.LtE: ast.Lt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.And: ast.Or, ast.Or: ast.And,
}


def _addresses(node, prefix=()):
    yield prefix, node
    for field, value in ast.iter_fields(node):
        if isinstance(value, ast.AST):
            yield from _addresses(value, prefix + ((field, None),))
        elif isinstance(value, list):
            for i, child in enumerate(value):
                if isinstance(child, ast.AST):
                    yield from _addresses(child, prefix + ((field, i),))


def _replace(tree, address, new_node):
    for field, index in address[:-1]:
        child = getattr(tree, field)
        tree = child if index is None else child[index]
    field, index = address[-1]
    if index is None:
        setattr(tree, field, new_node)
    else:
        getattr(tree, field)[index] = new_node


def candidates(source, task_id):
    tree = ast.parse(source)
    slots = [(path, node) for path, node in _addresses(tree)
             if type(node) in SWAPS or (isinstance(node, ast.Constant)
                                       and type(node.value) is int and -16 <= node.value <= 16)]
    random.Random("repair-v1:" + task_id).shuffle(slots)
    original = ast.unparse(tree)
    for path, node in slots:
        tree = ast.parse(source)
        replacement = (ast.Constant(node.value + 1) if isinstance(node, ast.Constant)
                       else SWAPS[type(node)]())
        _replace(tree, path, replacement)
        result = ast.unparse(tree) + "\n"
        if result.rstrip() != original:
            yield result


def derive(row, evaluate, max_chars):
    entry = row.get("entry_point", "solve")
    good = evaluate(row["code"], row["cases"], entry)
    if not good["passed"]:
        return None, "reference_rejected"
    for buggy in candidates(row["code"], row["id"]):
        verdict = evaluate(buggy, row["cases"], entry)
        if verdict["passed"] or verdict["n_passed"] == 0:
            continue
        prompt = (
            row["prompt"].rstrip() + "\n"
            "This implementation is wrong on some inputs. Fix it and return the full corrected function.\n"
            + buggy
        )
        if len(prompt) > max_chars:
            return None, "prompt_too_long"
        return dict(row, id="repair/" + row["id"], source_id=row["id"], prompt=prompt,
                    buggy=buggy, buggy_cases_passed=verdict["n_passed"], family="repair"), "included"
    return None, "no_single_partial_mutation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-prompt-chars", type=int, default=540)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmark.evaluate import evaluate

    args.output.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with args.output.open("w") as out:
        for line in args.input.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            result, label = derive(row, evaluate, args.max_prompt_chars)
            stats[label] += 1
            if result is not None:
                out.write(json.dumps(result, ensure_ascii=True) + "\n")
    print(json.dumps({"sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "counts": stats}, indent=2))


if __name__ == "__main__":
    main()
