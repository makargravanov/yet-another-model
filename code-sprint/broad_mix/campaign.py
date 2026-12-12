"""Resume the fixed remaining experiments after a worker interruption."""
import argparse
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

RUNS=Path("broad_mix/runs")
EXT=Path("broad_mix/cache/extended-pair/expanded")
RETR=Path("broad_mix/cache/retrieval")
COPY=Path("broad_mix/cache/copy-edit")
POOL="benchmark/cache/oci_extended/broad-filtered.jsonl"
INTERNAL=Path("broad_mix/cache/broad-val.jsonl")
MBPP=Path("benchmark/cache/mbpp/val.jsonl")
SYNTH=Path("combined/cache/val.jsonl")
MODELS=("stencil","rotary")


def label(group,model):
    return f"{model}-"+({"coverage":"corpus-coverage","retrieval":"retrieval",
                         "copy":"copy-edit","lr":"lr-0.003"}[group])+"-w128-17"


def scores(group):
    if group=="retrieval":
        return {"broad-retrieved":RETR/"broad-val.jsonl","mbpp-retrieved":RETR/"mbpp-val.jsonl",
                "broad-clean":INTERNAL,"mbpp-clean":MBPP,"synthetic":SYNTH}
    if group=="copy":
        return {"broad-copy-edit":RETR/"broad-val.jsonl","mbpp-copy-edit":RETR/"mbpp-val.jsonl"}
    return {"broad":INTERNAL,"mbpp":MBPP,"synthetic":SYNTH}


def ready(path, field):
    try:
        return field in json.loads(path.read_text())
    except (OSError,ValueError,TypeError):
        return False


def complete(group,model):
    run=RUNS/label(group,model)
    core=all(ready(run/(name+"-val.score.json"),"passed") for name in scores(group))
    return core and (group!="retrieval" or all(ready(run/(k+"-retrieval-effect.json"),"counts")
                                               for k in ("broad","mbpp")))


@contextmanager
def lock(path):
    with path.open("a") as file:
        try:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield file


def one(group,model):
    run=RUNS/label(group,model)
    run.mkdir(parents=True,exist_ok=True)
    with lock(run/".run.lock") as handle:
        if handle is None:
            return "busy"
        if complete(group,model):
            return "complete"
        mix={"retrieval":RETR/"mixture","copy":COPY/"mixture"}.get(group,EXT)
        sample=RETR/"broad-val.jsonl" if group in ("retrieval","copy") else INTERNAL
        steps=4500 if group=="coverage" else 1800
        with (run/"worker.log").open("a",encoding="utf-8") as log:
            def call(*args,stdout=log):
                subprocess.run([sys.executable,"-B",*map(str,args)],
                    check=True,stdout=stdout,stderr=log,pass_fds=(handle.fileno(),))

            call("architecture/train.py","--train",mix/"mixed.jsonl","--vocab-train",EXT/"vocab.jsonl",
                 "--val",sample,"--model",model,"--steps",steps,"--seed","17","--width","128",
                 "--batch","24","--threads","1","--symbols","8","--arg-slots","4",
                 "--val-every","300","--lr","0.003" if group=="lr" else "0.002",
                 "--out",run,"--recover")
            for name,tasks in scores(group).items():
                if ready(run/(name+"-val.score.json"),"passed"):
                    continue
                tag=name+"-val"
                if group=="copy":
                    fold=name.split("-")[0]
                    raw=run/(fold+"-raw.jsonl")
                    decoded=run/(tag+".jsonl")
                    call("architecture/generate.py","--checkpoint",run/"last.pt",
                         "--input",tasks,"--output",raw)
                    with (run/(fold+"-decoding.json")).open("w") as metadata:
                        call("-m","broad_mix.copy_edit","decode","--index",POOL,"--tasks",tasks,
                             "--predictions",raw,"--out",decoded,stdout=metadata)
                    call("-m","benchmark.evaluate",tasks,decoded,"--out",run/(tag+".score.json"),
                         "--details",run/(tag+".details.jsonl"))
                else:
                    call("reports/validate_snapshots.py","--tasks",tasks,"--out",run,
                         tag+"="+str(run/"last.pt"))
            if group=="retrieval":
                for short,tasks in (("broad",INTERNAL),("mbpp",MBPP)):
                    dest=run/(short+"-retrieval-effect.json")
                    if not ready(dest,"counts"):
                        call("-m","broad_mix.retrieval_effect","--tasks",tasks,"--hinted",RETR/(short+"-val.jsonl"),
                             "--train",POOL,"--run",run,"--split",short,"--out",dest)
        return "complete"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("groups",choices=("coverage","retrieval","lr","copy"),nargs="+")
    args=parser.parse_args()
    jobs={(g,k) for g in args.groups for k in MODELS if not complete(g,k)}
    order={g:i for i,g in enumerate(args.groups)}
    failed=[]
    end=time.monotonic()+7200
    with ThreadPoolExecutor(args.jobs) as pool:
        running={}
        while (jobs or running) and time.monotonic()<end:
            can=[(g,k) for g,k in jobs if g!="copy" or all(complete("retrieval",m) for m in MODELS)]
            for g,k in sorted(can,key=lambda row:(order[row[0]],row[1]))[:args.jobs-len(running)]:
                jobs.discard((g,k))
                running[pool.submit(one,g,k)]=(g,k)
            if not running:
                if not jobs:
                    break
                time.sleep(5)
                continue
            done,_=wait(running,timeout=5,return_when=FIRST_COMPLETED)
            for future in done:
                g,k=running.pop(future)
                try:
                    state=future.result()
                    print(label(g,k),state,flush=True)
                    if state=="busy":
                        jobs.add((g,k))
                        time.sleep(.5)
                except (OSError,ValueError,subprocess.CalledProcessError) as err:
                    failed.append((g,k))
                    print(label(g,k),"failed:",err,flush=True)
            if not running and failed and not can:
                break
    if failed or jobs:
        print(json.dumps(dict(failed=failed,remaining=sorted(jobs))),flush=True)
        sys.exit(1)


if __name__=="__main__":
    main()
