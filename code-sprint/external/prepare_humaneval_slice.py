"""Static, judge-compatible audit slice. Never runs original tests or Python solutions."""
import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

REVISION = "b9453e8f1865df0a0057a1383767caa400acfbcf"
URL = f"https://raw.githubusercontent.com/openai/human-eval/{REVISION}/data/HumanEval.jsonl.gz"


def literal(node):
    # Literal structures only, not calls, operators or name lookups.
    def safe(x):
        if type(x) in (str, int, float, bool) or x is None:
            return x
        if type(x) in (tuple, list):
            return [safe(a) for a in x]
        raise TypeError("unsupported literal")
    return safe(ast.literal_eval(node))


def is_candidate(x):
    return isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "candidate" and not x.keywords


def fixed_case(test):
    candidate, target = None, None
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        left, right = test.left, test.comparators[0]
        if is_candidate(left):
            candidate, target = left, right
        elif is_candidate(right):
            candidate, target = right, left
    elif is_candidate(test):
        candidate, target = test, ast.Constant(True)
    elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and is_candidate(test.operand):
        candidate, target = test.operand, ast.Constant(False)
    if candidate is None:
        return None
    try:
        return {"args":[literal(a) for a in candidate.args], "expected":literal(target)}
    except (ValueError, TypeError, RecursionError):
        return None


class Rename(ast.NodeTransformer):
    def __init__(self, symbol):
        self.symbol = symbol

    def visit_Name(self, node):
        if node.id == self.symbol:
            node.id = "solve"
        return node


def materialize(row, min_cases):
    original = ast.parse(row["prompt"] + row["canonical_solution"])
    entry = row["entry_point"]
    funcs = [x for x in original.body if isinstance(x, ast.FunctionDef) and x.name == entry]
    if len(funcs) != 1:
        return None, "entry_point"
    func = funcs[0]
    if (func.args.vararg or func.args.kwarg or func.args.posonlyargs or func.args.kwonlyargs
            or func.args.defaults or func.decorator_list):
        return None, "signature"
    spec = ast.get_docstring(func)
    if not spec:
        return None, "missing_docstring"
    cases = []
    for node in ast.walk(ast.parse(row["test"])):
        if isinstance(node, ast.Assert):
            case = fixed_case(node.test)
            if case and case not in cases:
                cases.append(case)
    if len(cases) < min_cases:
        return None, "not_enough_literal_tests"
    func.name = "solve"
    func.returns = None
    for arg in func.args.args:
        arg.annotation = None
    func.body = func.body[1:]  # omit exactly the known docstring
    Rename(entry).visit(func)
    code = ast.unparse(func) + "\n"
    prompt = f"Implement the Python function solve({', '.join(a.arg for a in func.args.args)}).\n"
    prompt += spec.replace(entry+"(", "solve(").strip()
    return dict(id=row["task_id"], prompt=prompt, code=code, cases=cases, family="public_audit",
                split="external", entry_point="solve"), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("external/cache"))
    parser.add_argument("--min-cases", type=int, default=3)
    parser.add_argument("--max-prompt-chars", type=int, default=360)
    parser.add_argument("--reference-check", action="store_true", help="use lab's guarded evaluator")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.reference_check:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from benchmark.evaluate import evaluate
    request = Request(URL, headers={"User-Agent":"yam-code-sprint-audit"})
    with urlopen(request, timeout=25) as response:
        raw = response.read(500_001)
    if len(raw) > 500_000:
        raise ValueError("unexpected upstream size")
    all_rows = [json.loads(line) for line in gzip.decompress(raw).splitlines() if line.strip()]
    excluded, selected = Counter(), []
    for row in all_rows:
        try:
            candidate, label = materialize(row, args.min_cases)
        except (ValueError, SyntaxError):
            excluded["cannot_parse"] += 1
            continue
        if candidate is None:
            excluded[label] += 1
        elif len(candidate["prompt"]) > args.max_prompt_chars:
            excluded["prompt_too_long"] += 1
        elif args.reference_check and not evaluate(candidate["code"], candidate["cases"],
                                                   candidate["entry_point"])["passed"]:
            excluded["reference_not_supported_by_guard"] += 1
        else:
            selected.append(candidate)
    out = args.out / "humaneval-literal-slice.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in selected))
    metadata = dict(source=URL, source_sha256=hashlib.sha256(raw).hexdigest(),
                    dataset_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                    original_rows=len(all_rows), included=len(selected), selected_ids=[r["id"] for r in selected],
                    reference_checked=args.reference_check, min_cases=args.min_cases,
                    max_prompt_chars=args.max_prompt_chars, excluded=excluded)
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
