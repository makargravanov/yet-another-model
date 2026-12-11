"""Generate and score a frozen set of checkpoints, using the guarded evaluator."""
import argparse
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--wait",type=float,default=0,help="seconds to wait for each checkpoint")
    parser.add_argument("checkpoints",nargs="+",help="label=/local/path.pt")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for spec in args.checkpoints:
        label,name=spec.split("=",1)
        if not label or any(not(c.isalnum() or c in "-_.") for c in label):
            raise ValueError(f"invalid label {label!r}")
        ckpt=Path(name)
        deadline=time.monotonic()+args.wait
        while not ckpt.is_file() and time.monotonic()<deadline:
            time.sleep(2)
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        out=args.out/(label+".jsonl")
        score=args.out/(label+".score.json")
        detail=args.out/(label+".details.jsonl")
        subprocess.run([sys.executable,"-B","architecture/generate.py","--checkpoint",str(ckpt),
                        "--input",str(args.tasks),"--output",str(out)],check=True)
        subprocess.run([sys.executable,"-B","-m","benchmark.evaluate",
                        str(args.tasks),str(out),"--out",str(score),"--details",str(detail)],check=True)


if __name__=="__main__":
    main()
