"""Generate one short edit action; compile it to a full Python function."""
import argparse
import hashlib
import json
from pathlib import Path
import tokenize

from benchmark.evaluate import read_jsonl
from benchmark.guard import Limit,Rejected,prepare
from broad_edit.prepare import positions,rules

ALLOWED={(r.old,r.new) for r in rules()}


def build_action(old,new):
    if (old,new) not in ALLOWED:
        raise ValueError("Out-of-grammar edit")
    return f"PATCH {old} TO {new}\n"


def apply(prompt,action):
    word=action.strip().split()
    if len(word)!=4 or word[0]!="PATCH" or word[2]!="TO" or (word[1],word[3]) not in ALLOWED:
        return ""
    old,new=word[1],word[3]
    if "\n# " not in prompt:
        return ""
    source=prompt.rsplit("\n# ",1)[0]
    try:
        sites=positions(source).get(old,[])
        if len(sites)!=1:
            return ""
        site=sites[0]
        if site.start[0]!=site.end[0]:
            return ""
        lines=source.splitlines(keepends=True)
        i=site.start[0]-1
        lines[i]=lines[i][:site.start[1]]+new+lines[i][site.end[1]:]
        edited="".join(lines)
        prepare(edited)
    except (SyntaxError,IndentationError,tokenize.TokenError,Rejected,Limit,ValueError,TypeError):
        return ""
    return edited


def dump(path,rows):
    data="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("train","apply","semantic"))
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--results",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    tasks=read_jsonl(args.tasks)
    if args.mode=="train":
        if {r["split"] for r in tasks.values()}!={"train"}:
            raise ValueError("Only training pairs provide labels.")
        new=[]
        for r in tasks.values():
            label=build_action(r["old"],r["new"])
            if apply(r["prompt"],label)!=r["code"]:
                raise ValueError(f"{r['id']}: edit compiler failed exact round trip")
            new.append(dict(r,code=label))
        print(len(new),dump(args.out,new))
    elif args.mode=="semantic":
        if {r["split"] for r in tasks.values()}!={"val"}:
            raise ValueError("Semantic phrasing is limited to this dev diagnostic.")
        from broad_edit.wording import semantic_variant
        print(len(tasks),dump(args.out,semantic_variant(tasks).values()))
    else:
        pred=read_jsonl(args.results)
        if tasks.keys()!=pred.keys() or {r["split"] for r in tasks.values()}!={"val"}:
            raise ValueError("Wrong pairing of dev inputs to generated actions")
        # No expected replacement, reference code, inputs or outputs used to decode.
        programs=[dict(id=u,code=apply(tasks[u]["prompt"],p["code"])) for u,p in pred.items()]
        print(sum(bool(r["code"]) for r in programs),dump(args.out,programs))


if __name__=="__main__":
    main()
