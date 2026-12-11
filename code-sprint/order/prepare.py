"""Controlled change of the address order, with exactly the same lexical content."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.audit import decode
from benchmark.generate import FINISH, OPS


def format_task(row,mode,rng):
    operations,finish=decode(row)
    typ="an integer" if row["family"]=="integer" else "a list of integers"
    units=[]
    for j,(name,numeral) in enumerate(operations,1):
        operation=OPS[row["family"]][name]
        phrase=operation.descriptions[rng.randrange(2)].format(numeral)
        units.append(f"Step {j}: {phrase}.")
    if mode=="reverse":
        units.reverse()
    elif mode=="shuffled" and len(units)>1:
        original=units.copy()
        while units==original:
            rng.shuffle(units)
    prompt=f"Implement solve(x) on {typ}. Apply the numbered steps in increasing order.\n"
    prompt+="\n".join(units)+"\n"+FINISH[finish].descriptions[0]
    return dict(row,prompt=prompt,address_order=mode)


def prepare(rows,mode):
    for row in rows:
        mode_for_row=mode
        key=hashlib.sha256(("order-selection:"+row["id"]).encode()).digest()[0]
        if mode=="mix":
            mode_for_row="ordered" if key<128 else "shuffled"
        yield format_task(row,mode_for_row,random.Random("order-phrasing-v1:"+row["id"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("order/cache"))
    parser.add_argument("--include-test",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    metadata={}
    splits=["train","val"]+(["test"] if args.include_test else [])
    for split in splits:
        records=[json.loads(line) for line in Path(f"benchmark/data/{split}.jsonl").read_text().splitlines()]
        forms=("mix",) if split=="train" else ("ordered","shuffled","reverse")
        for form in forms:
            new=list(prepare(records,form))
            name=f"{split}-{form}"
            raw="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in new).encode()
            (args.out/(name+".jsonl")).write_bytes(raw)
            metadata[name]=dict(count=len(new),modes=Counter(r["address_order"] for r in new),
                                sha256=hashlib.sha256(raw).hexdigest())
    (args.out/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
