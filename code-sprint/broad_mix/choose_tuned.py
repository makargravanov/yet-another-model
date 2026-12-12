"""Apply the predeclared development-only learning-rate selection rule."""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def choice(base,arch):
    ranked=[]
    key=None
    for lr in (0.001,0.002,0.003):
        name=f"{arch}-lr-{lr:.3f}-w128-17" if lr!=0.002 else f"{arch}-corpus-expanded-w128-17"
        run=base/name
        cfg=load(run/"config.json")
        current=(cfg["fingerprints"],cfg["steps"],cfg["seed"],cfg["params"],cfg["tokenizer"])
        if key is not None and current!=key:
            raise ValueError(f"{name}: changing more than the optimizer rate.")
        key=current
        if lr!=cfg["lr"]:
            raise ValueError(f"{name}: unexpected rate.")
        e=json.loads((run/"events.jsonl").read_text().splitlines()[-1])
        if e["step"]!=cfg["steps"]:
            raise ValueError(f"{name}: not completed.")
        quality=[load(run/f"{s}-val.score.json")["passed"] for s in ("broad","mbpp","synthetic")]
        ranked.append(dict(label=name,lr=lr,internal=quality[0],mbpp=quality[1],
                           synthetic=quality[2],train_cpu_sec=e["train_cpu_sec"]))
    ranked.sort(key=lambda c:(-c["internal"],-c["mbpp"],c["train_cpu_sec"],c["lr"]))
    return ranked[0]["label"],ranked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    pairs={a:choice(Path("broad_mix/runs"),a) for a in ("stencil","rotary")}
    chosen=dict(chosen={a:row[0] for a,row in pairs.items()},
                all_rates={a:row[1] for a,row in pairs.items()},
                criterion="internal dev functional, MBPP dev functional, lower CPU")
    printed=json.dumps(chosen,indent=2)+"\n"
    args.out.write_text(printed)
    print(printed,end="")


if __name__=="__main__":
    main()
