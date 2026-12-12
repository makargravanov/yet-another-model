"""Independently verify and optionally seal the paired, broad-128-clean training sets."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .evaluate import evaluate, read_jsonl
from .guard import prepare
from .natural_exclude import body_hash, prompt_hash
from .oci import VERSION, control_flow, references, signatures
from .oci_audit import CORPUS_PIN, TOPIC_REVIEW, require
from .oci_extend import CACHE, EXT, FROZEN, PINS, REV, baseline, prior_keys


PAIRED_SHA = "40f349b5b1a212f180cadc5e550715a5b5e932adb8ae9b00b438e8e7ef4eec1c"
BROAD_SHA = "ba5f26861af6592075e8137a5d9ca25e18b8561ed68b5a972b9a6be6e1da18ed"


def get(cache, name, files):
    path = cache / f"{name}.jsonl"
    record = read_jsonl(path)
    meta = files[name]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"], "Output pin mismatch")
    require(len(record) == meta["n"], "Wrong task count")
    require(sum(len(r["cases"]) for r in record.values()) == meta["cases"], "Wrong probe count")
    return list(record.values())


def check_extra(extra, original):
    (texts, programs, shapes), _ = references()  # prior one-way exclusions only
    seen_texts, seen_shapes, seen_ids = prior_keys(original)
    groups, kinds = Counter(), Counter()
    constant = repeated = 0
    for row in extra:
        uid = row["id"].removeprefix("oci/")
        require(row["id"].startswith("oci/") and uid not in seen_ids, "Repeated source ID")
        seen_ids.add(uid)
        fn = prepare(row["code"])
        header, spec = row["prompt"].split("\n")
        signature = row["code"].splitlines()[0].removeprefix("def ").removesuffix(":")
        require(header == f"Implement the Python function {signature}.", "Mismatched signature")
        require(not TOPIC_REVIEW.search(spec), "Unexpected topic")
        require(prompt_hash(spec) == row["spec_sha256"], "Incorrect description hash")
        prompts = {row["source_prompt_sha256"], row["spec_sha256"], prompt_hash(row["prompt"])}
        require(prompts.isdisjoint(texts) and prompts.isdisjoint(seen_texts), "Prompt collision")
        seen_texts.update(prompts)
        shape, coarse = signatures(fn)
        require(shape == row["body_shape_sha256"] and coarse == row["group_sha256"],
                "Mismatched structural fingerprints")
        require(shape not in shapes and shape not in seen_shapes and body_hash(fn) not in programs,
                "Overlapping programs")
        seen_shapes.add(shape)
        kind = control_flow(fn)
        require(kind == row["control_flow"] and row["family"] == f"oci_{kind}", "Bad family")
        groups[coarse] += 1
        kinds[kind] += 1
        cases = row["cases"]
        distinct = len({json.dumps(x["args"]) for x in cases})
        require(3 <= distinct <= len(cases) <= 32, "Weak checks")
        constant += len({json.dumps(x["expected"]) for x in cases}) == 1
        repeated += distinct < len(cases)
    return dict(new_rows=len(extra), extra_groups=len(groups), extra_families=kinds,
                single_expected=constant, repeated_inputs=repeated)


def verify(cache=EXT):
    original, paired, holdout, denied = baseline()
    require((CACHE / "READY").read_text().strip() == f"1233 {CORPUS_PIN}", "Parent marker changed")
    meta = json.loads((cache / "manifest.json").read_text())
    require(meta["source_rev"] == REV and meta["parent_version"] == VERSION, "Wrong release")
    require(meta["inputs"] == {p.name: v for p, v in FROZEN.items()}, "Wrong frozen inputs")
    require(meta["original_filter_counts"] == denied, "Changed train exclusions")
    source = {r["number"]: (r["size"], r["sha256"]) for r in meta["shards"]}
    require(source == PINS and len(meta["shards"]) == len(PINS), "Unexpected extension shards")
    files = meta["files"]
    require(files["original-filtered"]["sha256"] == PAIRED_SHA and
            files["broad-filtered"]["sha256"] == BROAD_SHA, "Changes to frozen training sets")
    checked = get(cache, "checked", files)
    extra = get(cache, "extra", files)
    train = get(cache, "train", files)
    filtered = get(cache, "original-filtered", files)
    broad = get(cache, "broad-filtered", files)
    require(checked == original + extra, "Changed parent lineage")
    require((cache / "checked.jsonl").read_bytes().startswith((CACHE / "checked.jsonl").read_bytes()),
            "Parent not a byte-identical prefix")
    require(sum(r["counts"].get("included", 0) for r in meta["shards"]) == len(extra),
            "Wrong per-shard total")
    require(filtered == paired and broad == paired + extra, "Paired controls misaligned")
    require((cache / "broad-filtered.jsonl").read_bytes().startswith(
            (cache / "original-filtered.jsonl").read_bytes()), "Control not a byte-identical prefix")
    require(train == [r for r in broad if r["id"].startswith("oci/")], "OCI train drift")
    result = check_extra(extra, original)
    for row in broad:
        require(row["split"] == "train" and row["entry_point"] == "solve", "Unexpected role")
        require(not holdout.collisions(row), "Broad-128 intersection")
        require(evaluate(row["code"], row["cases"])["passed"], "Bounded replay failed")
    return dict(**result, n=len(broad), sha256=files["broad-filtered"]["sha256"],
                cases=files["broad-filtered"]["cases"], paired_control=len(paired),
                dev_fine=len(holdout.fine), dev_coarse=len(holdout.coarse),
                train_dev_overlap=dict(prompt=0, body=0, fine=0, coarse=0, id=0))


def release(cache=EXT):
    summary = verify(cache)
    marker = f"{summary['n']} {summary['sha256']}\n"
    ready = cache / "READY"
    if ready.exists():
        require(ready.read_text() == marker, "A different digest was already sealed")
        return summary
    (cache / "audit.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    tmp = cache / "READY.tmp"
    tmp.write_text(marker, encoding="ascii")
    tmp.replace(ready)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=EXT)
    parser.add_argument("--seal", action="store_true", help="Mark broad-filtered.jsonl ready")
    args = parser.parse_args()
    print(json.dumps((release if args.seal else verify)(args.cache), indent=2))
