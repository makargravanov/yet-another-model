"""Summarize local model runs without loading weights or showing absolute paths."""
import argparse
import json
from pathlib import Path


def load(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):
        return {}


def events(path):
    try:
        lines=path.read_text().splitlines()
    except FileNotFoundError:
        return []
    out=[]
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def collect(root):
    configs=[]
    for parent in ("architecture/runs","prior/runs","repair/runs","planning/runs","rich-results","combined/runs","patch/runs","wording/runs","order/runs"):
        base=root/parent
        configs.extend(sorted(base.glob("*/config.json")))
    rows=[]
    for f in configs:
        run=f.parent
        cfg=load(f)
        ev=events(run/"events.jsonl")
        latest=next((x for x in reversed(ev) if x.get("event")=="train"),{})
        if not cfg:
            continue
        scores={}
        for p in (run/"val-summary.json",*sorted(run.glob("*.score.json"))):
            if found:=load(p):
                scores[p.name]={
                    k:found[k] for k in ("pass_at_1","n","syntax_rate","by_challenge","by_family") if k in found
                }
        rows.append(dict(
            run=run.relative_to(root).as_posix(),model=cfg.get("model"),seed=cfg.get("seed"),
            params=cfg.get("params"),width=cfg.get("width"),init=cfg.get("init"),
            phase=ev[-1].get("event") if ev else "created",step=latest.get("step"),
            intended_steps=cfg.get("steps"),done=bool(latest.get("step")==cfg.get("steps") and (run/"last.pt").is_file()),
            cpu_sec=latest.get("train_cpu_sec"),target_tokens=latest.get("target_tokens"),
            presteps=cfg.get("presteps"),symbols=cfg.get("symbols"),
            train_sha256=cfg.get("fingerprints",{}).get("train"),scores=scores))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    data=collect(args.root)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    for x in data:
        summary=", ".join(f"{n}:{r.get('pass_at_1',0):.3f}" for n,r in x["scores"].items())
        status="done" if x["done"] else f'{x["phase"]} {x["step"]}/{x["intended_steps"]}'
        print(f'{x["run"]}: {status}; cpu={x["cpu_sec"]}; {summary}')


if __name__=="__main__":
    main()
