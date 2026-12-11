"""Repair tasks that cannot be reconstructed from their request alone.

A short edit request identifies one changed slot, but omits the original
functionality specification. The model must preserve the supplied program.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

MARK={
 ast.Add:"+", ast.Sub:"-", ast.Mult:"*", ast.FloorDiv:"//", ast.Mod:"%",
 ast.Gt:">", ast.GtE:">=", ast.Lt:"<", ast.LtE:"<=", ast.Eq:"==", ast.NotEq:"!=",
 ast.And:"and", ast.Or:"or",
}


def changes(before,after,path=()):
    if type(before) is not type(after):
        yield (path,before,after)
        return
    if isinstance(before,ast.Constant):
        if type(before.value) is not type(after.value) or before.value!=after.value:
            yield path,before,after
        return
    if isinstance(before,ast.AST):
        for name,value in ast.iter_fields(before):
            yield from changes(value,getattr(after,name),path+(name,))
        return
    if isinstance(before,list):
        if len(before)!=len(after):
            yield (path,before,after)
            return
        for idx,(left,right) in enumerate(zip(before,after)):
            yield from changes(left,right,path+(idx,))
        return
    if before!=after:
        yield (path,before,after)


def tag(node):
    if type(node) in MARK:
        return "operator",MARK[type(node)]
    if isinstance(node,ast.Constant) and type(node.value) is int:
        return "integer literal",str(node.value)
    return None


def convert(row):
    buggy=row.get("buggy")
    if not buggy:
        return None
    original=ast.parse(row["code"])
    mutant=ast.parse(buggy)
    diff=list(changes(mutant,original))
    if len(diff)!=1:return None
    path,before,after=diff[0]
    if path[:3]!=("body",0,"body") or len(path)<4 or type(path[3]) is not int:
        return None
    b,a=tag(before),tag(after)
    if not b or not a or b[0]!=a[0]:
        return None
    index=path[3]
    stmt=mutant.body[0].body[index]
    if sum(tag(n)==b for n in ast.walk(stmt))!=1:
        return None
    entry=row.get("entry_point","solve")
    request=(f"Make one edit in {entry}. Count the top-level statements of its body from one. "
             f"In statement {index+1}, replace the {b[0]} {b[1]} with {a[1]}. "
             "Keep everything else unchanged and return the full corrected Python function.")
    return dict(row,id="patch/"+row["id"],source_id=row["id"],family="minimal_patch",
                challenge=b[0],instruction=request,prompt=request+"\n\nFunction to edit:\n"+buggy)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("patch/cache"))
    parser.add_argument("--include-test",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    metadata={}
    for split in (("train","val","test") if args.include_test else ("train","val")):
        inputs=Path(f"external/cache/repair-{split}.jsonl").read_text().splitlines()
        records=[]
        for line in inputs:
            row=json.loads(line)
            out=convert(row)
            if out is not None:
                assert out["split"]==split
                records.append(out)
        raw="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in records).encode()
        dst=args.out/(split+".jsonl")
        dst.write_bytes(raw)
        metadata[split]=dict(count=len(records),challenge=Counter(r["challenge"] for r in records),
                             sha256=hashlib.sha256(raw).hexdigest())
    (args.out/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
