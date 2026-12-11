"""Score behavior and exact AST repair independently; execute neither source."""
import argparse
import ast
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.evaluate import individual,metrics,read_jsonl


def as_ast(s):
    try:
        return ast.dump(ast.parse(s),include_attributes=False)
    except (SyntaxError,ValueError,TypeError):
        return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",type=Path)
    parser.add_argument("predictions",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    tasks,preds=map(read_jsonl,(args.tasks,args.predictions))
    rows=list(individual(tasks,preds))
    summary=metrics(rows)
    ast_ok=0
    for row in rows:
        key=row["id"]
        reference=as_ast(tasks[key]["code"])
        if reference is not None and as_ast(preds.get(key,{}).get("code",""))==reference:
            ast_ok+=1
    summary["exact_repaired_ast"]=ast_ok
    payload=json.dumps(summary,indent=2,ensure_ascii=False)+"\n"
    if args.out:
        args.out.write_text(payload)
    print(payload,end="")


if __name__=="__main__":
    main()
