"""Eval the latest saved step of each matched training run under one CPU ceiling."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def load(p):
    return json.loads(p.read_text())


def manifest(run):
    cfg=load(run/"config.json")
    events=[json.loads(line) for line in (run/"events.jsonl").read_text().splitlines()]
    steps={r["step"]:r for r in events if r.get("event")=="train"}
    total=steps.get(cfg["steps"])
    if not total:
        raise ValueError(f"{run}: no finished training run.")
    samples={step:run/f"step-{step}.pt" for step in steps if (run/f"step-{step}.pt").is_file()}
    samples[cfg["steps"]]=run/"last.pt"
    return cfg,steps,total,samples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("runs",type=Path,nargs="+")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[(r,*manifest(r)) for r in args.runs]
    core=("fingerprints","steps","width","batch","seed","symbols","arg_slots")
    sets=[tuple(json.dumps(cfg.get(k),sort_keys=True) for k in core) for _,cfg,*_ in rows]
    if len(set(sets))!=1:
        raise ValueError("Runs must share train/val lexicon, width/seed/steps, batches and slots.")
    cap=min(total["train_cpu_sec"] for _,_,_,total,_ in rows)
    refs={}
    for run,cfg,steps,total,samples in rows:
        possible=[s for s in samples if steps[s]["train_cpu_sec"]<=cap]
        if not possible:
            raise ValueError(f"{run}: no saved step at or below ceiling.")
        i=max(possible)
        refs[run.name]=dict(step=i,train_cpu_sec=steps[i]["train_cpu_sec"],
                            final_cpu_sec=total["train_cpu_sec"],params=cfg["params"],result={})
        for label,task in (("internal","broad_mix/cache/broad-val.jsonl"),
                           ("mbpp","benchmark/cache/mbpp/val.jsonl")):
            key=f"{run.name}-{label}"
            subprocess.run([sys.executable,"-B","reports/validate_snapshots.py","--tasks",task,
                            "--out",str(args.out),f"{key}={samples[i]}"],check=True,
                            stdout=subprocess.DEVNULL)
            score=load(args.out/(key+".score.json"))
            refs[run.name]["result"][label]={k:score[k] for k in ("passed","n","syntax_rate")}
    result=dict(cpu_ceiling=cap,
                note="Latest available step at or below minimum final CPU; same schedule, not interpolated.",
                models=refs)
    report=json.dumps(result,indent=2)+"\n"
    (args.out/"summary.json").write_text(report)
    print(report,end="")


if __name__=="__main__":
    main()
