"""Verify matching validation conditions and compare by ID; reads no checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.evaluate import read_jsonl

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(path, summary):
    if digest(path) != summary["local_details_sha256"]:
        raise ValueError(f"{path}: wrong verdict file")
    data = read_jsonl(path)
    if len(data) != summary["n"] or sum(r["passed"] for r in data.values()) != summary["passed"]:
        raise ValueError("Invalid pass count")
    return data


def paired(a, b):
    """Report right-only wins and left-only losses on the same IDs."""
    if a.keys() != b.keys():
        raise ValueError("ID mismatch")
    gained = sum(r["passed"] and not a[i]["passed"] for i, r in b.items())
    lost = sum(not r["passed"] and a[i]["passed"] for i, r in b.items())
    return dict(gained=gained, lost=lost)


def example(prompts, reference, candidate, candidate_pass):
    ids = [i for i in reference if reference[i]["passed"] != candidate[i]["passed"]
           and candidate[i]["passed"] == candidate_pass]
    if not ids:
        return None
    uid = min(ids, key=lambda i:(len(prompts[i]),i))
    return dict(id=uid, original_prompt=prompts[uid], rclock=reference[uid]["code"],
                tail=candidate[uid]["code"], tail_passed=candidate_pass)


def compare(seed, local):
    probes = read(HERE / f"anchor_validation_{seed}.json")
    controls = read(HERE / f"anchor_control_{seed}.json")
    if (probes["plan_sha256"] != digest(HERE / "ANCHOR_PLAN.md")
            or controls["prompt_plan_sha256"] != probes["plan_sha256"]
            or controls["plan_sha256"] != digest(HERE / "ANCHOR_CONTROL_PLAN.md")):
        raise ValueError("Unexpected protocol")
    for key in ("seed", "batch", "cap", "split"):
        if probes[key] != controls[key]:
            raise ValueError(f"{key} mismatch")
    p = probes["settings"]
    group = {"stencil":p["stencil-128"], "tail":p["stencil_tail-128"], **controls["settings"]}
    common = group["stencil"]
    for info in group.values():
        for key in ("width", "seed", "center", "train_position_counts", "data"):
            if info[key] != common[key]:
                raise ValueError(f"Different {key}")
        if info["variants"].keys() != common["variants"].keys():
            raise ValueError("Different intervention grid")
    val = HERE.parent/"combined/cache/val.jsonl"
    if digest(val) != common["data"]["val"]:
        raise ValueError("Unexpected validation tasks")
    prompts = {i:r["prompt"] for i,r in read_jsonl(val).items() if r["suite"] != "repair"}
    pipe = read_jsonl(HERE.parent/"benchmark/data/val.jsonl")
    if {i.removeprefix("synthesis/"):s for i,s in prompts.items() if i.startswith("synthesis/")} != {i:r["prompt"] for i,r in pipe.items()}:
        raise ValueError("Non-identical pipeline prompts")
    clean, report = {}, {}
    for variant, ref in common["variants"].items():
        result, offset, outputs = {}, None, {}
        for label, item in group.items():
            summary = item["variants"][variant]
            folder = local / f"{item['kind']}-128-{seed}"
            d = read(folder / f"{variant}-offsets.json")
            if offset is not None and d != offset:
                raise ValueError("Inferred offsets differ between models")
            offset = d
            for treatment in ("original", "anchor"):
                metrics = summary[treatment]
                if metrics["source_tokens"] != ref["original"]["source_tokens"]:
                    raise ValueError("Prompt length mismatch")
                verdicts = record(folder / f"{variant}-{treatment}.jsonl", metrics)
                if verdicts.keys() != d.keys():
                    raise ValueError("Missing or extra IDs")
                if treatment == "original":
                    original = verdicts
                else:
                    outputs[label] = verdicts
                    if any(summary["paired"][k] != v for k,v in paired(original, verdicts).items()):
                        raise ValueError("Within-model disagreement mismatch")
            if variant == "clean":
                clean[label] = outputs[label]
        result["anchor_passes"] = {k:sum(r["passed"] for r in v.values()) for k,v in outputs.items()}
        result["tail_vs_rclock"] = paired(outputs["rclock"], outputs["tail"])
        result["stencil_vs_rclock"] = paired(outputs["rclock"], outputs["stencil"])
        if variant not in ("familiar","order"):
            result["anchor_vs_own_clean"] = {k:paired(clean[k],v) for k,v in outputs.items()}
        if variant == "prefix32":
            result["shortest_disagreements"] = [
                example(prompts, outputs["rclock"], outputs["tail"], won) for won in (True,False)]
        report[variant] = result
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "anchor_comparison.json")
    p.add_argument("--local", type=Path, default=HERE / "runs/signature-anchor")
    args = p.parse_args()
    output = dict(split="mixed validation, no repairs", n=768, paired="gained/lost by first named model",
                  seeds={seed:compare(seed,args.local) for seed in (17,83)})
    args.out.write_text(json.dumps(output, indent=2) + "\n")

