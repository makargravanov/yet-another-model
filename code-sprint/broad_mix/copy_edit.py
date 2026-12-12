"""One learned COPY action followed, when needed, by ordinary Python output."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from architecture.lex import formals
from benchmark.evaluate import evaluate,read_jsonl

COPY="COPY"


def public_names(code):
    try:
        tree=ast.parse(code)
    except (SyntaxError,ValueError,TypeError,OverflowError,RecursionError):
        return None
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
        return None
    fn=tree.body[0]
    if fn.name!="solve" or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
        return None
    return tuple(a.arg for a in fn.args.posonlyargs+fn.args.args)


def learn_label(task,training_index):
    picked=training_index.get(task.get("retrieved_id"))
    if picked is None:
        return task,False
    c=picked["code"]
    names,end=formals(task["prompt"])
    if not end or public_names(c)!=names:
        return task,False
    if evaluate(c,task["cases"],task.get("entry_point","solve"))["passed"]:
        return dict(task,code=COPY+"\n"),True
    return task,False


def expand(pred,task,index):
    if pred["code"].strip()!=COPY:
        return pred,False
    r=index.get(task.get("retrieved_id"))
    names,end=formals(task["prompt"])
    safe=r is not None and end and public_names(r["code"])==names
    return dict(id=pred["id"],code=r["code"] if safe else ""),True


def emit(path,rows):
    payload="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("train","decode"))
    parser.add_argument("--index",type=Path,required=True)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    idx,tasks=(read_jsonl(p) for p in (args.index,args.tasks))
    if {r["split"] for r in idx.values()}!={"train"}:
        raise ValueError("COPY index only uses verified train source")
    if args.mode=="train":
        if ({r["split"] for r in tasks.values()}!={"train"} or tasks.keys()!=idx.keys()
                or any(not r["prompt"].startswith(idx[u]["prompt"])
                       or r["code"]!=idx[u]["code"] or r["cases"]!=idx[u]["cases"]
                       or u==r.get("retrieved_id") for u,r in tasks.items())):
            raise ValueError("COPY supervision is allowed only on matched training targets.")
        expanded=[learn_label(q,idx) for q in tasks.values()]
    else:
        if not args.predictions:
            raise ValueError("Provide the model predictions for decoding.")
        pred=read_jsonl(args.predictions)
        if tasks.keys()!=pred.keys() or tasks.keys()&idx.keys():
            raise ValueError("Use exact unseen prompt IDs with disjoint train index.")
        # Pass only the prompt/public retrieval ID into the deterministic decoder.
        inputs={u:dict(prompt=r["prompt"],retrieved_id=r.get("retrieved_id"))
                for u,r in tasks.items()}
        expanded=[expand(p,inputs[u],idx) for u,p in pred.items()]
    digest=emit(args.out,(r for r,_ in expanded))
    print(json.dumps(dict(n=len(expanded),copy=sum(x for _,x in expanded),sha256=digest)))


if __name__=="__main__":
    main()
