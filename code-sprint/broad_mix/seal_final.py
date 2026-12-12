"""Write the frozen two-suite test protocol without generating any predictions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from broad_mix.freeze_mbpp import closed_configuration,digest

ROOT=Path("broad_mix/runs")
SEED=17
RANK=Path("retrieval_rank/runs/rank.pt")
RANK_HASH="62aefa5a3d1a6b39750d33945a4b7f124a52c2a50fe3aa3eec3f1795d7f6b95d"
TRAIN=Path("benchmark/cache/oci_extended/broad-filtered.jsonl")
TRAIN_HASH="ba5f26861af6592075e8137a5d9ca25e18b8561ed68b5a972b9a6be6e1da18ed"
ARCH=("stencil","rotary","rclock")
MATCH=("stencil","rotary")


def freeze(run):
    cfg,final,checkpoint=closed_configuration(run)
    return dict(label=run.name,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                model=cfg["model"],width=cfg["width"],params=cfg["params"],seed=cfg["seed"],
                steps=cfg["steps"],train_cpu_sec=final["train_cpu_sec"],training=cfg["fingerprints"])


def group(accepted,missing,name,run_labels):
    paths=[ROOT/r for r in run_labels]
    try:
        frozen=[freeze(p) for p in paths]
    except (OSError,ValueError,KeyError) as err:
        missing[name]=str(err)
        return
    accepted[name]=frozen


def load(path):
    return json.loads(path.read_text())


def put(path,data):
    with path.open("x",encoding="utf-8") as file:
        json.dump(data,file,indent=2,ensure_ascii=False)
        file.write("\n")


def prepare_inputs(root):
    mb=Path("benchmark/cache/mbpp")
    fresh=Path("fresh_eval/cache")
    fixed=load(Path("fresh_eval/frozen.json"))
    mb_sha=load(mb/"manifest.json")["partitions"]["test"]["sha256"]
    if digest(mb/"test.jsonl")!=mb_sha or digest(TRAIN)!=TRAIN_HASH:
        raise ValueError("Frozen task or train bytes changed")
    new={}
    cmd=lambda *args:subprocess.run([sys.executable,"-B","-m","broad_mix.final_retrieval",*map(str,args)],
                                   check=True,capture_output=True,text=True).stdout.strip()
    for label,tasks,task_sha,public,public_sha in (
            ("mbpp",mb/"test.jsonl",mb_sha,root/"mbpp-prompts.jsonl",None),
            ("fresh",fresh/"tasks.jsonl",fixed["sha256"]["tasks.jsonl"],fresh/"prompts.jsonl",fixed["sha256"]["prompts.jsonl"])):
        if digest(tasks)!=task_sha:
            raise ValueError("Unexpected sealed task file bytes")
        if public_sha is None:
            public_sha=cmd("prompts","--tasks",tasks,"--task-sha",task_sha,"--out",public)
        if digest(public)!=public_sha:
            raise ValueError("Unexpected prompt-only bytes")
        hinted=root/(label+"-hints.jsonl")
        hint_sha=cmd("context","--prompts",public,"--prompt-sha",public_sha,"--train",TRAIN,
                     "--train-sha",TRAIN_HASH,"--out",hinted)
        new[label]=dict(label=label,tasks=str(tasks),tasks_sha256=task_sha,prompts=str(public),
                        input_sha256=public_sha,hinted=str(hinted),hint_sha256=hint_sha)
    return new


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--tuned",type=Path,help="Frozen, predeclared development selections")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    direct,missing={},{}
    for seed in (17,83):
        group(direct,missing,f"original-w128-{seed}",[f"{a}-w128-{seed}" for a in ARCH])
    group(direct,missing,"original-w224-17",[f"{a}-w224-17" for a in ARCH])
    for cell in ("control","expanded","coverage"):
        group(direct,missing,f"strict-{cell}",[f"{a}-corpus-{cell}-w128-{SEED}" for a in MATCH])
    if args.tuned:
        chosen=load(args.tuned)["chosen"]
        group(direct,missing,"development-tuned",[chosen[a] for a in MATCH])
    hinted={}
    group(hinted,missing,"retrieval-context",[f"{a}-retrieval-w128-{SEED}" for a in MATCH])
    source=prepare_inputs(args.out)
    choose={}
    for suite,meta in source.items():
        seen=set()
        records=[]
        for cell,items in [*direct.items(),*hinted.items()]:
            for item in items:
                if item["label"] in seen:
                    continue
                seen.add(item["label"])
                context=cell in hinted
                records.append(dict(item,cohort=cell,context=context,tasks=meta["tasks"],
                                   tasks_sha256=meta["tasks_sha256"],
                                   input=meta["hinted" if context else "prompts"],
                                   input_sha256=meta["hint_sha256" if context else "input_sha256"]))
        freeze_path=args.out/(suite+"-recipe.json")
        put(freeze_path,dict(stage=f"closed {suite}, full-function greedy",
             max_new_tokens=192,models=records))
        choose[suite]=dict(recipe_sha256=digest(freeze_path),models=len(records),
                           tasks_sha256=meta["tasks_sha256"],input_sha256=meta["input_sha256"],
                           hint_sha256=meta["hint_sha256"])
    if digest(RANK)!=RANK_HASH:
        raise ValueError("Designated reranker weights changed")
    rank_plan=args.out/"rank-recipe.json"
    put(rank_plan,dict(lookup=dict(checkpoint=str(RANK),checkpoint_sha256=RANK_HASH,
                                   train_sha256=TRAIN_HASH,top_k=10,seed=17),
                        suites=list(source.values())))
    selection=dict(direct={k:[r["label"] for r in v] for k,v in direct.items()},
                   hinted={k:[r["label"] for r in v] for k,v in hinted.items()},
                   excluded_incomplete=missing,benchmarks=choose,
                   rank_plan_sha256=digest(rank_plan))
    put(args.out/"selection.json",selection)
    print(json.dumps(selection,indent=2))


if __name__=="__main__":
    main()
