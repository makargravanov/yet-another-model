"""Preserve local atomic validation snapshots of running primary arms."""
import argparse
import os
from pathlib import Path
import time

import torch


def capture(run, step):
    source, target = run / "last.pt", run / f"step-{step}.pt"
    if not source.is_file() or target.exists():
        return target.exists()
    pending = run / f"capture-{step}.tmp"
    try:
        try:
            os.link(source,pending)
        except FileNotFoundError:
            return False
        state = torch.load(pending,map_location="cpu",weights_only=True)
        if state["meta"]["step"] == step:
            os.replace(pending,target)
            return True
        return False
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",nargs="+",type=int,required=True)
    parser.add_argument("--seconds",type=int,default=1200)
    parser.add_argument("runs",nargs="+",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    pending={(run,step) for run in args.runs for step in args.steps}
    end=time.monotonic()+args.seconds
    while pending and time.monotonic()<end:
        for run,step in sorted(pending):
            if capture(run,step):
                print(run,step,flush=True)
                pending.discard((run,step))
        if pending and all((run/"step-1800.pt").is_file() for run in args.runs):
            break
        if pending:
            time.sleep(3)
    print("unavailable:",[(str(r),s) for r,s in sorted(pending)],flush=True)


if __name__=="__main__":
    main()
