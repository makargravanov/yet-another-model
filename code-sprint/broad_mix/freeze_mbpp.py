"""Seal final checkpoints before evaluating the guard-compatible MBPP test slice."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def closed_configuration(run):
    cfg=json.loads((run/"config.json").read_text())
    lines=(run/"events.jsonl").read_text().splitlines()
    final=json.loads(lines[-1])
    checkpoint=run/"last.pt"
    if (final.get("event")!="train" or final.get("step")!=cfg["steps"]
            or not checkpoint.is_file() or cfg["params"]>10_000_000):
        raise ValueError(f"{run}: not a valid complete final checkpoint")
    return cfg,final,checkpoint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--tasks",type=Path,default=Path("benchmark/cache/mbpp/test.jsonl"))
    parser.add_argument("--expect-sha256",required=True)
    parser.add_argument("runs",type=Path,nargs="+")
    args=parser.parse_args()
    task_hash=digest(args.tasks)
    if task_hash!=args.expect_sha256:
        raise ValueError("Pinned MBPP test bytes do not match")
    names=[p.name for p in args.runs]
    if len(set(names))!=len(names):
        raise ValueError("Run directory basenames must be unique")
    summary=dict(stage="Closed matched English coding comparisons, filtered MBPP test only",
                 selection="Final checkpoints of complete predeclared architecture/data pairs. No test tuning.",
                 evaluator="Greedy full Python, 192-token cap, bounded interpreter",
                 max_new_tokens=192,models=[])
    for run in args.runs:
        cfg,final,path=closed_configuration(run)
        summary["models"].append(dict(
            label=run.name,checkpoint=str(path),checkpoint_sha256=digest(path),
            tasks=str(args.tasks),tasks_sha256=task_hash,model=cfg["model"],
            width=cfg["width"],params=cfg["params"],seed=cfg["seed"],steps=cfg["steps"],
            train_cpu_sec=final["train_cpu_sec"],training=cfg["fingerprints"]))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2)
        file.write("\n")


if __name__=="__main__":
    main()
