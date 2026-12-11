"""Coarse structural error signatures for already-scored candidates.

Not all AST mismatch is a semantic mistake. Count only unsuccessful programs;
guarded behavioral verdict remains the primary result.
"""
import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path


def shape(source):
    try:
        tree=ast.parse(source)
    except SyntaxError:
        return None
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
        return None
    body=tree.body[0].body
    groups=[]
    for st in body:
        nodes=list(ast.walk(st))
        literals=tuple((type(n.value).__name__,repr(n.value)) for n in nodes
                       if isinstance(n,ast.Constant))
        op_names=tuple(type(n).__name__ for n in nodes
                       if isinstance(n,(ast.operator,ast.unaryop,ast.cmpop,ast.boolop)))
        calls=tuple(n.func.id if isinstance(n.func,ast.Name)
                    else n.func.attr if isinstance(n.func,ast.Attribute) else "?"
                    for n in nodes if isinstance(n,ast.Call))
        groups.append((type(st).__name__,op_names,calls,literals))
    return groups


def label(reference,candidate):
    if candidate is None:
        return "not_one_parseable_function"
    if reference is None:
        return "reference_missing"
    if len(reference)!=len(candidate):
        return "different_statement_count"
    if [v[:3] for v in reference]!=[v[:3] for v in candidate]:
        return "different_statement_or_operation"
    if reference!=candidate:
        return "same_ops_different_literals"
    return "same_coarse_shape_other_error"


def rows(path):
    return {r["id"]:r for r in (json.loads(s) for s in path.read_text().splitlines() if s.strip())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",type=Path)
    parser.add_argument("predictions",type=Path)
    parser.add_argument("verdicts",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    task,pred,verdict=map(rows,(args.tasks,args.predictions,args.verdicts))
    total=defaultdict(Counter)
    samples={}
    for id_,row in task.items():
        name=row.get("challenge","ungrouped")
        answer=pred.get(id_,{}).get("code","")
        if verdict.get(id_,{}).get("passed"):
            category="functional_pass"
        else:
            category=label(shape(row["code"]),shape(answer))
            samples.setdefault(name+"/"+category,dict(id=id_,prompt=row["prompt"],generated=answer))
        total[name][category]+=1
    result=json.dumps(dict(counts=total,examples=samples),indent=2,ensure_ascii=False)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(result)
    print(result,end="")


if __name__=="__main__":
    main()
