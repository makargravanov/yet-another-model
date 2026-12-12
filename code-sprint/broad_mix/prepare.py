"""Static structure-group holdout over a vetted training-only external source."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from benchmark.evaluate import read_jsonl

SEED = 27410371
MIN_DISTINCT = 256
PRIMITIVES = {
    "abs","all","any","bool","chr","dict","enumerate","float","int","len",
    "list","max","min","ord","pow","range","reversed","round","set","sorted",
    "str","sum","tuple","zip",
}


class BlankIdentifiers(ast.NodeTransformer):
    """Preserve operations, node roles, known builtin names and equality relations."""
    def __init__(self):
        self.names = {}

    def identifier(self, name):
        if name in PRIMITIVES:
            return name
        return self.names.setdefault(name, f"var{len(self.names)}")

    def visit_Name(self,node):
        return ast.Name(id=self.identifier(node.id),ctx=node.ctx)

    def visit_arg(self,node):
        return ast.arg(arg=self.identifier(node.arg))

    def visit_Constant(self,node):
        return ast.Constant(value=type(node.value).__name__)


def group_key(code):
    t = ast.parse(code)
    if len(t.body) != 1 or not isinstance(t.body[0],ast.FunctionDef):
        raise ValueError("Expected one standalone function")
    fn=t.body[0]
    if (fn.body and isinstance(fn.body[0],ast.Expr)
            and isinstance(fn.body[0].value,ast.Constant)
            and isinstance(fn.body[0].value.value,str)):
        fn.body=fn.body[1:]
    fn.name="solve"
    fn.returns=None
    t=BlankIdentifiers().visit(t)
    return hashlib.sha256(ast.dump(t,include_attributes=False).encode()).hexdigest()


def write(path,rows):
    data="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    path.write_bytes(data)
    return dict(n=len(rows),sha256=hashlib.sha256(data).hexdigest(),
                families=Counter(r.get("family","uncategorized") for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broad",type=Path,required=True)
    parser.add_argument("--mbpp",type=Path,default=Path("benchmark/cache/mbpp/train.jsonl"))
    parser.add_argument("--out",type=Path,default=Path("broad_mix/cache"))
    parser.add_argument("--cap",type=int,default=2048)
    args=parser.parse_args()
    broad,mbpp=(read_jsonl(p) for p in (args.broad,args.mbpp))
    if args.cap<MIN_DISTINCT or len(broad)<MIN_DISTINCT or set(broad)&set(mbpp):
        raise ValueError("Need at least 256 distinct non-overlapping broad tasks")
    if any(row.get("split")!="train" for row in [*broad.values(),*mbpp.values()]):
        raise ValueError("Only originally training-role data can be loaded.")
    selected=sorted(broad.values(),key=lambda r:str(r["id"]))
    random.Random(SEED).shuffle(selected)
    selected=selected[:args.cap]
    groups=defaultdict(list)
    for row in selected:
        groups[group_key(row["code"])].append(row)
    keys=sorted(groups)
    random.Random(SEED+1).shuffle(keys)
    desired=min(128,round(len(selected)*.12))
    train,dev=[],[]
    for k in keys:
        g=groups[k]
        if len(dev)<desired and len(g)<=max(4,desired//4):
            dev.extend(dict(r,split="val",internal_group=k) for r in g)
        else:
            train.extend(dict(r,internal_group=k) for r in g)
    if len(dev)<16 or len(train)<220:
        raise ValueError("Group diversity or usable training data too low.")
    args.out.mkdir(parents=True,exist_ok=True)
    results = dict(seed=SEED,cap=args.cap,groups=len(keys),
                   broad_parent_sha256=hashlib.sha256(args.broad.read_bytes()).hexdigest())
    results["dev"]=write(args.out/"broad-val.jsonl",dev)
    results["train"]=write(args.out/"broad-train.jsonl",train+list(mbpp.values()))
    (args.out/"manifest.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
