"""Frozen inference-only nearest retrieval for the final independent audits."""
import argparse
import json
from pathlib import Path
import time

from benchmark.evaluate import individual,metrics,read_jsonl
from broad_mix.freeze_mbpp import digest
from broad_mix.retrieval_prepare import Index,append


def sealed(path,expected):
    if digest(path)!=expected:
        raise ValueError(f"{path}: checksum mismatch")
    return read_jsonl(path)


def prompt_only(rows):
    for u,r in rows.items():
        yield dict(id=u,prompt=r["prompt"],entry_point=r.get("entry_point","solve"))


def write_jsonl(out,items):
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as file:
        for record in items:
            print(json.dumps(record,ensure_ascii=True),file=file)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prompts","context","score"))
    parser.add_argument("--tasks",type=Path)
    parser.add_argument("--task-sha")
    parser.add_argument("--prompts",type=Path)
    parser.add_argument("--prompt-sha")
    parser.add_argument("--train",type=Path)
    parser.add_argument("--train-sha")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="prompts":
        tasks=sealed(args.tasks,args.task_sha)
        if {r["split"] for r in tasks.values()} not in ({"test"},{"external"}):
            raise ValueError("This runner is for the sealed test suites.")
        write_jsonl(args.out,prompt_only(tasks))
        print(digest(args.out))
        return
    train,prompts=(sealed(path,sha) for path,sha in ((args.train,args.train_sha),
                                                    (args.prompts,args.prompt_sha)))
    if train.keys()&prompts.keys() or {r["split"] for r in train.values()}!={"train"}:
        raise ValueError("Retrieval memory must be disjoint, training only.")
    if any(set(r)-{"id","prompt","entry_point"} for r in prompts.values()):
        raise ValueError("Retrieval sees only public prompt metadata.")
    begin=time.process_time()
    index=Index(train.values())
    hits={u:index.nearest(r,forbid_group=True) for u,r in prompts.items()}
    sec=time.process_time()-begin
    if args.mode=="context":
        write_jsonl(args.out,(append(r,hits[u]) for u,r in prompts.items()))
        print(digest(args.out))
        return
    tasks=sealed(args.tasks,args.task_sha)
    if {r["split"] for r in tasks.values()} not in ({"test"},{"external"}) or tasks.keys()!=prompts.keys():
        raise ValueError("Inconsistent original test tasks")
    if any(tasks[u]["prompt"]!=r["prompt"] for u,r in prompts.items()):
        raise ValueError("Prompt-only inputs do not correspond to evaluator prompts")
    pred={u:dict(id=u,code=r["code"]) for u,r in hits.items() if r is not None}
    result=metrics(list(individual(tasks,pred)))
    result.update(index_and_rank_cpu_sec=round(sec,5),train_sha256=args.train_sha,
                  task_sha256=args.task_sha,input_sha256=args.prompt_sha,
                  note="One nearest same-arity training function, 720-byte index cap, no validator during retrieval.")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(result["passed"],"/",result["n"])


if __name__=="__main__":
    main()
