"""Diagnose what changed after supplying a train-only related code example."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from benchmark.evaluate import evaluate,read_jsonl
from broad_mix.retrieval_prepare import NOTE


def shape(code):
    try:
        return ast.dump(ast.parse(code),include_attributes=False)
    except (SyntaxError,ValueError,TypeError,OverflowError,RecursionError):
        return None


def study(tasks,train,hinted,answers_t,answers_c):
    ids=tasks.keys()
    if any(records.keys()!=ids for records in (hinted,answers_t,answers_c)):
        raise ValueError("Mismatched original/prompt/prediction IDs")
    if (ids&train.keys() or {r["split"] for r in tasks.values()}!={"val"}
            or {r["split"] for r in train.values()}!={"train"}):
        raise ValueError("Development-only, index only training samples")
    counts=Counter()
    for uid,q in tasks.items():
        doc=hinted[uid]
        if not doc["prompt"].startswith(q["prompt"]):
            raise ValueError("Only natural prompt suffix context should differ")
        seen=train.get(doc.get("retrieved_id"))
        src="" if seen is None else seen["code"]
        entry=q.get("entry_point","solve")
        if seen and doc["prompt"]!=q["prompt"]+NOTE+src:
            raise ValueError("Unexpected retrieved text")
        same=shape(answers_t[uid]["code"])
        copied=seen is not None and same is not None and same==shape(src)
        hit=lambda code:evaluate(code,q["cases"],entry)["passed"]
        hint_correct=hit(src)
        with_hint=hit(answers_t[uid]["code"])
        without_hint=hit(answers_c[uid]["code"])
        cells=("copy" if hint_correct else "copy_fails",
               "guided" if with_hint else "guided_fails",
               "unprompted" if without_hint else "unprompted_fails")
        counts["/".join(cells)]+=1
        counts["n"]+=1
        counts["hints_present"]+=seen is not None
        counts["copy_passed"]+=hint_correct
        counts["guided_passed"]+=with_hint
        counts["unprompted_passed"]+=without_hint
        counts["guided_same_ast_with_hint"]+=copied
        counts["guided_passed_same_ast_with_hint"]+=copied and with_hint
        counts["guided_passed_with_bad_hint"]+=not hint_correct and with_hint
        counts["guided_only_with_bad_hint"]+=not hint_correct and with_hint and not without_hint
    return dict(counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--hinted",type=Path,required=True)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--split",choices=("broad","mbpp"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    paths=(args.tasks,args.train,args.hinted,args.run/(args.split+"-retrieved-val.jsonl"),
           args.run/(args.split+"-clean-val.jsonl"))
    report=dict(counts=study(*map(read_jsonl,paths)),
                note="Guided pass with failing snippet does not prove program editing; the network may ignore the hint and synthesize independently.")
    encoded=json.dumps(report,indent=2,sort_keys=True)+"\n"
    args.out.write_text(encoded)
    print(encoded,end="")


if __name__=="__main__":
    main()
