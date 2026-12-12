"""Evaluate checkpoint recipes whose hashes were recorded before opening test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(row,out,extra):
    name=row["label"]
    if not name or Path(name).name!=name:
        raise ValueError(f"invalid label {name}")
    checkpoint=Path(row["checkpoint"])
    tasks=Path(row["tasks"])
    inputs=Path(row.get("input",row["tasks"]))
    input_sha=row.get("input_sha256",row["tasks_sha256"])
    if (digest(checkpoint)!=row["checkpoint_sha256"] or digest(tasks)!=row["tasks_sha256"]
            or digest(inputs)!=input_sha):
        raise ValueError(f"frozen checksum mismatch: {name}")
    predictions=out/(name+".jsonl")
    score=out/(name+".score.json")
    details=out/(name+".details.jsonl")
    if score.is_file():
        gm=predictions.with_suffix(".jsonl.metrics.json")
        if gm.is_file():
            observed = json.loads(gm.read_text())
            if (observed.get("checkpoint_sha256") == row["checkpoint_sha256"]
                    and observed.get("input_sha256") == input_sha):
                return name,json.loads(score.read_text())
    with (out/(name+".log")).open("w") as log:
        subprocess.run([sys.executable,"-B","architecture/generate.py",
                        "--checkpoint",str(checkpoint),"--input",str(inputs),
                        "--output",str(predictions),"--threads","1",
                        "--max-new-tokens",str(extra)],check=True,stdout=log,stderr=subprocess.STDOUT)
        subprocess.run([sys.executable,"-B","-m","benchmark.evaluate",
                        str(tasks),str(predictions),"--out",str(score),"--details",str(details)],
                       check=True,stdout=log,stderr=subprocess.STDOUT)
    result=json.loads(score.read_text())
    print(name,result["passed"],"/",result["n"],flush=True)
    return name,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipes",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,choices=(1,2),default=2)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    info=json.loads(args.recipes.read_text())
    with ThreadPoolExecutor(args.jobs) as pool:
        results=dict(pool.map(lambda row:run(row,args.out,info["max_new_tokens"]),info["models"]))
    (args.out/"summary.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
