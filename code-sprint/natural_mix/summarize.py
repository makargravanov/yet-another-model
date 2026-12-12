"""Condense paired run logs without publishing prompts, predictions or weights."""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def subset(score):
    keys=("n","passed","pass_at_1","syntax_rate","supported_rate","statuses",
          "exact_formals","passed_with_exact_formals")
    return {key:score[key] for key in keys if key in score}


def summarize(run):
    cfg=load(run/"config.json")
    end=json.loads((run/"events.jsonl").read_text().splitlines()[-1])
    if end.get("event")!="train" or end.get("step")!=cfg["steps"]:
        raise ValueError(f"{run}: unfinished checkpoint")
    files=sorted(p for p in run.glob("*.json")
                 if p.name.endswith(".score.json") or p.name.endswith("-masked.json")
                 or p.name in ("rename-synthetic.json","rename-mbpp.json"))
    return dict(model=cfg["model"], seed=cfg["seed"], width=cfg["width"],
                fingerprint=cfg["fingerprints"], params=cfg["params"], train_n=cfg["train_n"],
                steps=end["step"], train_cpu_sec=end["train_cpu_sec"],
                examples=end["examples"], source_tokens=end["source_tokens"],
                target_tokens=end["target_tokens"], arg_slots=cfg.get("arg_slots",0),
                arg_control=cfg.get("arg_control",False), val_nll=end["val_nll"],
                results={p.name:subset(load(p)) for p in files})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("runs",type=Path,nargs="+")
    args=parser.parse_args()
    result={run.name:summarize(run) for run in args.runs}
    if len(result)!=len(args.runs):
        raise ValueError("Provide unique run names")
    encoded=json.dumps(result,indent=2)+"\n"
    args.out.write_text(encoded)
    for k,v in result.items():
        print(k,v["params"],v["train_cpu_sec"],
              {name:(sub["passed"],sub["n"]) for name,sub in v["results"].items()})


if __name__=="__main__":
    main()
