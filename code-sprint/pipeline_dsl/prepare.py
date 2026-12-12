"""Materialize paired datasets with a vocabulary fitted on both train formats."""
import hashlib
import json
from pathlib import Path

from benchmark.evaluate import read_jsonl
from pipeline_dsl.compile_plan import decode, encode


ROOT = Path("pipeline_dsl/cache")
INP = Path("benchmark/data")


def dump(rows, path):
    raw = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode()
    path.write_bytes(raw)
    return {"n": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    spec = json.loads((INP/"manifest.json").read_text())
    output = {"original": spec, "datasets": {}}
    for split in ("train", "val", "test"):
        path = INP / f"{split}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["splits"][split]["sha256"]:
            raise ValueError(f"Unexpected original pipeline split {split}")
        raw = list(read_jsonl(path).values())
        plans = [dict(r, code=encode(r["code"], r["family"])) for r in raw]
        if any(decode(a["code"]) != b["code"] for a,b in zip(plans, raw)):
            raise ValueError(f"{split} plan does not round trip")
        output["datasets"][f"dsl-{split}"] = dump(plans, ROOT/f"dsl-{split}.jsonl")
        if split == "train":
            for fmt, rows in (("python",raw), ("dsl",plans)):
                assert {r["split"] for r in rows} == {"train"}
            vocabulary = [dict(id=str(i), prompt=r["prompt"], code=r["code"]) for i,r in enumerate(raw+plans)]
            output["vocabulary"] = dump(vocabulary, ROOT/"vocab.jsonl")
    (ROOT/"manifest.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    build()
