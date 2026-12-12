"""Measure whether a model preserves an unrelated, explicitly requested signature."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from architecture.lex import LEXEME, formals
from benchmark.evaluate import evaluate, read_jsonl

SEED = 771309


def renamed(task):
    prompt = task["prompt"]
    names, end = formals(prompt)
    body = prompt[end:]
    if not names or set(names) & set(LEXEME.findall(body)):
        return None  # Do not silently change a description that refers to a formal.
    repl = [
        "q_" + hashlib.sha256(f"{SEED}:{task['id']}:{i}".encode()).hexdigest()[:9]
        for i in range(len(names))
    ]
    signature = "solve(" + ", ".join(repl) + ")"
    header = re.sub(r"solve\([^)]*\)$", signature, prompt[:end], flags=re.IGNORECASE)
    return dict(id=task["id"], prompt=header+body, cases=task["cases"],
                split=task["split"], entry_point=task.get("entry_point","solve"), formals=repl)


def fidelity(code, expected):
    try:
        tree=ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0],ast.FunctionDef):
        return False
    fn=tree.body[0]
    return fn.name=="solve" and [a.arg for a in fn.args.posonlyargs+fn.args.args]==expected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--predictions",type=Path)
    args=parser.parse_args()
    tasks=read_jsonl(args.tasks)
    if {r["split"] for r in tasks.values()} != {"val"}:
        raise ValueError("This override is experimental and development-only.")
    if not args.predictions:
        selection=[r for row in tasks.values() if (r:=renamed(row)) is not None]
        if not selection:
            raise ValueError("No meaning-preserving changes.")
        args.out.write_text("".join(json.dumps(r)+"\n" for r in selection))
        print(f"{len(selection)}/{len(tasks)} signatures changed")
    else:
        pred=read_jsonl(args.predictions)
        if pred.keys()!=tasks.keys():
            raise ValueError("Prediction IDs must exactly match selected cases.")
        counts=dict(n=len(tasks), passed=0, exact_formals=0, passed_with_exact_formals=0)
        for k,r in tasks.items():
            code=pred[k]["code"]
            passed=evaluate(code,r["cases"],r["entry_point"])["passed"]
            named=fidelity(code,r["formals"])
            counts["passed"]+=passed
            counts["exact_formals"]+=named
            counts["passed_with_exact_formals"]+=passed and named
        stats=json.dumps(counts,indent=2)+"\n"
        args.out.write_text(stats)
        print(stats,end="")


if __name__=="__main__":
    main()
