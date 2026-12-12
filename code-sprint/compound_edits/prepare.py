"""Combine independent one-site edits; the guard must distinguish both legs."""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tokenize

from benchmark.evaluate import evaluate,read_jsonl,same_value
from benchmark.guard import Interpreter,Limit,Rejected,prepare
from broad_mix.prepare import group_key
from broad_edit.prepare import Edit,positions,update_ast
from broad_edit.wording import semantic_request
from broad_edit_action.actions import ALLOWED,build_action


def apply(source,ops):
    if len(ops)!=2 or len({old for old,_ in ops})!=2:
        return None
    if any(o not in ALLOWED for o in ops):
        return None
    try:
        by=positions(source)
        changes=[]
        for old,new in ops:
            if len(by.get(old,()))!=1:
                return None
            t=by[old][0]
            if t.start[0]!=t.end[0]:
                return None
            i=t.start[0]-1
            changes.append((i,t.start[1],t.end[1],new))
        lines=source.splitlines(keepends=True)
        for i,start,end,word in sorted(changes,reverse=True):
            lines[i]=lines[i][:start]+word+lines[i][end:]
        edited="".join(lines)
        prepare(edited)
    except (SyntaxError,IndentationError,tokenize.TokenError,Rejected,Limit,ValueError,TypeError):
        return None
    return edited


def guarded_pair(a,b):
    if a["original"]!=b["original"] or a["split"]!=b["split"]:
        raise ValueError("Invalid source group")
    source=a["original"]
    ops=[(a["old"],a["new"]),(b["old"],b["new"])]
    both=apply(source,ops)
    if both is None:
        return None
    tree=ast.parse(source)
    if not all(update_ast(tree.body[0],Edit(r["family"],r["old"],r["new"])) for r in (a,b)):
        return None
    if ast.dump(tree,include_attributes=False)!=ast.dump(ast.parse(both),include_attributes=False):
        return None
    if [r["args"] for r in a["cases"]]!=[r["args"] for r in b["cases"]]:
        raise ValueError("Mismatched original case inputs")
    fn=prepare(both)
    old=prepare(source)
    cases=[]
    d=[0,0,0]
    for left,right in zip(a["cases"],b["cases"]):
        args=left["args"]
        try:
            expected=Interpreter(fn,args).run()
            before=Interpreter(old,args).run()
        except (Limit,Rejected,ValueError,TypeError,ArithmeticError,LookupError,RecursionError):
            return None
        try:
            back=json.loads(json.dumps(expected))
        except (TypeError,ValueError):
            return None
        if not same_value(expected,back):
            return None
        cases.append(dict(args=args,expected=expected))
        for i,x in enumerate((left["expected"],right["expected"],before)):
            d[i]+=not same_value(expected,x)
    if not all(d) or not evaluate(both,cases)["passed"]:
        return None
    label="".join(build_action(*op) for op in ops)
    id_="cmp/"+hashlib.sha256((a["id"]+":"+b["id"]).encode()).hexdigest()[:16]
    return dict(id=id_,original=source,entry_point="solve",split=a["split"],
                family="/".join(sorted((a["family"],b["family"]))),label=label,code=both,
                challenge="two-edits",cases=cases,contrast="both-vs-individual",
                distinguishes=d)


def wording(row):
    literal=f"Change {row['old']} to {row['new']} at its unique token."
    return literal,semantic_request(row)


def render(result,a,b,condition):
    lr,sr=wording(a)
    lr2,sr2=wording(b)
    if condition=="literal":
        edit=lr+" "+lr2
    elif condition=="reversed":
        edit=lr2+" "+lr
    elif condition=="semantic":
        edit=sr+" "+sr2
    elif condition=="mixed":
        edit=lr+" "+sr2
    else:
        raise ValueError(condition)
    return dict(result,prompt=result["original"]+"\n# "+edit+" Return the full function.")


def records(path,role):
    grouped=defaultdict(list)
    for r in read_jsonl(path).values():
        if r["split"]!=role:
            raise ValueError("Only train and OCI development inputs can be used.")
        grouped[r["source"]].append(r)
    result=[]
    for group in grouped.values():
        if len(group)!=2:
            continue
        a,b=group
        paired=guarded_pair(a,b)
        if paired:
            result.append((paired,a,b))
    return result


def write(path,rows):
    data="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    path.write_bytes(data)
    return dict(n=len(rows),sha256=hashlib.sha256(data).hexdigest(),
                probes=sum(len(r["cases"]) for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("compound_edits/cache"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    train=records(Path("broad_edit/cache/train.jsonl"),"train")
    dev=records(Path("broad_edit/cache/val.jsonl"),"val")
    original_n=len(dev)
    shapes={group_key(r[key]) for r,_,_ in train for key in ("original","code")}
    dev=[(r,a,b) for r,a,b in dev if all(group_key(r[k]) not in shapes for k in ("original","code"))]
    if len(train)<200 or len(dev)<16:
        raise ValueError(f"Too few independent compounds: {len(train)}, {len(dev)}")
    output={}
    source=[]
    for r,a,b in train:
        v=hashlib.sha256(r["id"].encode()).hexdigest()
        mode="literal" if int(v[0],16)<8 else ("reversed" if int(v[0],16)<12 else "mixed")
        query=render(r,a,b,mode)
        # Reversed instruction order uses the other serialization order,
        # but the compiler applies both edits relative to the original.
        label=r["label"] if mode!="reversed" else "\n".join(reversed(r["label"].splitlines()))+"\n"
        source.append(dict(query,code=label))
    output["train"]=write(args.out/"train.jsonl",source)
    for mode in ("literal","reversed","semantic"):
        output[mode]=write(args.out/(mode+".jsonl"),[render(r,a,b,mode) for r,a,b in dev])
    output["excluded_dev_shape_matches"]=original_n-len(dev)
    (args.out/"manifest.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
