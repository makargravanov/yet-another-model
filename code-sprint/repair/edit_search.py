"""A non-neural local-edit baseline, using only explicitly public cases.

This deliberately assumes one small operator/literal mutation, matching the
synthetic repair family. It is not a generally capable Python editor.
"""
import argparse
import ast
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmark.evaluate import evaluate, individual, metrics
from external.prepare_repair import _addresses, _replace

GROUPS=((ast.Add,ast.Sub,ast.Mult),(ast.Lt,ast.LtE,ast.Gt,ast.GtE),
        (ast.Eq,ast.NotEq),(ast.And,ast.Or))


def variants(source):
    parsed=ast.parse(source)
    for path,node in _addresses(parsed):
        if isinstance(node,ast.Constant) and type(node.value) is int and abs(node.value)<=18:
            alternatives=[ast.Constant(node.value-1),ast.Constant(node.value+1)]
        else:
            alternatives=[k() for group in GROUPS if type(node) in group
                          for k in group if type(node) is not k]
        for new in alternatives:
            tree=ast.parse(source)
            _replace(tree,path,new)
            yield ast.unparse(tree)+"\n"


def choose(source,public,entry,budget):
    metrics=evaluate(source,public,entry)
    if metrics["passed"]:
        return source,0
    winner,best=source,metrics["n_passed"]
    count=0
    for change in variants(source):
        if count>=budget:
            break
        count+=1
        score=evaluate(change,public,entry)
        if score["passed"]:
            return change,count
        if score["n_passed"]>best:
            winner,best=change,score["n_passed"]
    return winner,count


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",type=Path)
    parser.add_argument("--public-size",type=int,default=4)
    parser.add_argument("--budget",type=int,default=64)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.public_size<1 or args.budget<0:
        raise ValueError("bad budget")
    rows=[json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    private,base,chosen={},{},{}
    attempted=0
    start,cpu=time.monotonic(),time.process_time()
    for row in rows:
        cases=row["cases"]
        if len(cases)<=args.public_size:
            continue
        key=row["id"]
        original=row["buggy"]
        code,n=choose(original,cases[:args.public_size],row.get("entry_point","solve"),args.budget)
        attempted+=n
        base[key]={"id":key,"code":original}
        chosen[key]={"id":key,"code":code}
        private[key]=dict(row,cases=cases[args.public_size:])
    report=dict(baseline=metrics(list(individual(private,base))),final=metrics(list(individual(private,chosen))),
                public_size=args.public_size,max_edits=args.budget,edits_considered=attempted,
                wall_sec=time.monotonic()-start,cpu_sec=time.process_time()-cpu)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print("public",args.public_size,"private passed",report["baseline"]["passed"],
          "->",report["final"]["passed"],"/",report["final"]["n"],"search variants",attempted)


if __name__=="__main__":
    main()
