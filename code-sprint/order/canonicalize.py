"""Known-format, prompt-only symbolic control for numbered instructions."""
import argparse
import json
from pathlib import Path
import re
import time

STEP=re.compile(r"Step ([1-9][0-9]*): .+")


def sorted_steps(prompt):
    lines=prompt.splitlines()
    locations=[]
    steps={}
    for i,line in enumerate(lines):
        match=STEP.fullmatch(line)
        if match:
            number=int(match.group(1))
            if number in steps:
                raise ValueError("duplicate step")
            locations.append(i)
            steps[number]=line
    if not locations or sorted(steps)!=list(range(1,len(locations)+1)):
        raise ValueError("step labels must be contiguous")
    for number,index in enumerate(locations,1):
        lines[index]=steps[number]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--match",type=Path,help="check recovery against ordered control (not used by rewrite)")
    args=parser.parse_args()
    data=[json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    start=time.process_time()
    transformed=[dict(id=row["id"],prompt=sorted_steps(row["prompt"])) for row in data]
    cpu=time.process_time()-start
    if args.match:
        truth={r["id"]:r["prompt"] for r in map(json.loads,args.match.read_text().splitlines())}
        assert len(truth)==len(transformed)
        assert all(truth[x["id"]]==x["prompt"] for x in transformed)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text("".join(json.dumps(r,ensure_ascii=True)+"\n" for r in transformed))
    print(json.dumps({"rows":len(transformed),"sort_cpu_sec":cpu,"same_as_ordered":bool(args.match)}))


if __name__=="__main__":
    main()
