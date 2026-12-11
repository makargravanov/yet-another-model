"""Combine original synthesis, loop/conditional synthesis and repair safely by split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("combined/cache"))
    parser.add_argument("--include-test",action="store_true",
                        help="materialize test only after training settings are frozen")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    metadata={}
    for split in (("train","val","test") if args.include_test else ("train","val")):
        inputs=(("synthesis",Path(f"benchmark/data/{split}.jsonl")),
                ("control_flow",Path(f"benchmark/rich/data/{split}.jsonl")),
                ("repair",Path(f"external/cache/repair-{split}.jsonl")))
        dst=args.out/(split+".jsonl")
        rows=[]
        for suite,path in inputs:
            for line in path.read_text().splitlines():
                if line.strip():
                    row=json.loads(line)
                    if row["split"]!=split:
                        raise ValueError(f"{path}: wrong split")
                    rows.append(dict(row,id=suite+"/"+row["id"],suite=suite))
        if len({r["id"] for r in rows})!=len(rows):
            raise ValueError("duplicate IDs within combined split")
        raw="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
        dst.write_bytes(raw)
        metadata[split]=dict(count=len(rows),suites=Counter(r["suite"] for r in rows),
                             sha256=hashlib.sha256(raw).hexdigest())
    (args.out/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
