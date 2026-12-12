"""Language mixture study on the already frozen narrow OCI edits."""
import argparse
import hashlib
import json
from pathlib import Path

from benchmark.evaluate import read_jsonl
from broad_edit.wording import semantic_request
from broad_edit_action.actions import build_action,apply,dump


def phrasing2(r):
    old,new,kind=r["old"],r["new"],r["family"]
    if kind=="number":
        return f"Bump the integer {old} up by {int(new)-int(old)}."
    if kind=="boundary":
        if new.endswith("="):
            return f"With the {old} test, a value right on the boundary should also pass."
        return f"With the {old} test, a value right on the boundary should stop passing."
    if kind=="equality":
        check="match" if new=="==" else "differ"
        return f"Make the {old} operator check whether its operands {check}."
    if kind=="builtin":
        which="smallest" if new=="min" else "largest"
        return f"The {old} call needs to pick the {which} value, not what it does now."
    if kind=="method":
        case="upper" if new.endswith("upper") else "lower"
        action=f"check for {case} case" if new.startswith("is") else f"convert to {case} case"
        return f"Use the {old} method's counterpart to {action}."
    raise ValueError(f"Unknown kind: {kind}")


def render(r,request):
    return r["original"]+"\n# "+request+" Return the full function."


def mixed(row):
    uid=row["id"]
    use_semantic=int(hashlib.sha256(("semantic-mix-v1:"+uid).encode()).hexdigest()[0],16)<8
    task=dict(row,code=build_action(row["old"],row["new"]))
    if use_semantic:
        task["prompt"]=render(row,semantic_request(row))
    if apply(task["prompt"],task["code"])!=row["code"]:
        raise ValueError(f"{uid}: changed behavior when rendering phrasing")
    return task,use_semantic


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("broad_edit_action/cache/semantic-mix"))
    args=parser.parse_args()
    train,val=map(read_jsonl,map(Path,("broad_edit/cache/train.jsonl","broad_edit/cache/val.jsonl")))
    if ({r["split"] for r in train.values()}!={"train"}
            or {r["split"] for r in val.values()}!={"val"} or train.keys()&val.keys()):
        raise ValueError("Unexpected edit roles")
    generated=[mixed(r) for r in train.values()]
    novel=[dict(r,prompt=render(r,phrasing2(r))) for r in val.values()]
    result=dict(train=len(train),explicit=sum(not k for _,k in generated),
                semantic=sum(k for _,k in generated),dev=len(val),train_sha256=dump(
                args.out/"train.jsonl",(r for r,_ in generated)),
                novel_sha256=dump(args.out/"novel.jsonl",novel))
    data=json.dumps(result,indent=2)+"\n"
    (args.out/"manifest.json").write_text(data)
    print(data,end="")


if __name__=="__main__":
    main()
