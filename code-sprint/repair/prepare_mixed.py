"""Combine independently split synthesis and repair rows deterministically."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("repair/cache"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    metadata={}
    for split in ("train","val","test"):
        source=Path(f"benchmark/data/{split}.jsonl").read_text()
        repair=Path(f"external/cache/repair-{split}.jsonl").read_text()
        all_rows=[json.loads(line) for part in (source,repair) for line in part.splitlines() if line.strip()]
        assert all(r["split"]==split for r in all_rows)
        ids=[r["id"] for r in all_rows]
        assert len(set(ids))==len(ids)
        payload="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in all_rows).encode()
        (args.out/(split+".jsonl")).write_bytes(payload)
        metadata[split]=dict(n=len(all_rows),repairs=sum(r["id"].startswith("repair/") for r in all_rows),
                             sha256=hashlib.sha256(payload).hexdigest())
    (args.out/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
