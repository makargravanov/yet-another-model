"""Audit generated training data before marking a corpus ready. Never run candidate Python."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .evaluate import evaluate, read_jsonl
from .guard import prepare
from .natural_exclude import body_hash, prompt_hash
from .oci import CACHE, REV, SHARDS, VERSION, control_flow, references, signatures

CORPUS_PIN = "97adee43c55a013e1af5318e99c9271577c5297d462e02532f34e599dcf27a8e"
PREFIX_PINS = {
    256: "2ab7fb44e7a70902b17d463d34dd4261b8a2e0735a1a1c65e22d5e740daeddb3",
    512: "b133d4d786db056576a92500b483efd5000ecf16e172b63265340e7e1e3ebe72",
    1024: "e4917887e2b1646856a02621cefc92821660358323cf0b6ebcea1bf42f416a2a",
}
TOPIC_REVIEW = re.compile(
    r"\b(?:medical|medicine|gun|rifle|drugs?|cannons?|bomb|missile|firearm|nuclear|violence|lasers?|"
    r"targeting|kill|cyber|cryptography|victim|poison|prison|criminal|suspect|detonator|suicide|"
    r"battle|hacking|hostile|invader|assert|doctest|example)\b|>>>", re.I)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(cache=CACHE):
    info = json.loads((cache / "manifest.json").read_text())
    require(info["version"] == VERSION and info["source_revision"] == REV, "Source mismatch")
    require(info["shards"] == list(map(list, SHARDS)), "Wrong shard pins")
    summary = info["files"]["checked.jsonl"]
    path = cache / "checked.jsonl"
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    require(sha == summary["sha256"] == CORPUS_PIN, "Artifact mismatch")
    data = read_jsonl(path)
    require(len(data) == info["candidate_counts"]["included"] == summary["n"], "Wrong count")
    for n in (256, 512, 1024):
        if len(data) < n:
            continue
        name = f"checked-{n}.jsonl"
        part = (cache / name).read_bytes()
        require(part == b"".join(raw.splitlines(keepends=True)[:n]), "Not a stable prefix")
        prefix_digest = hashlib.sha256(part).hexdigest()
        require(prefix_digest == info["files"][name]["sha256"], "Bad prefix hash")
        require(prefix_digest == PREFIX_PINS[n], "Changed initial prefix")
    (prior_texts, prior_programs, prior_shapes), _ = references()
    prompts, shapes, groups, kinds = set(), set(), Counter(), Counter()
    total = constant = repeated = 0
    for uid, item in data.items():
        require(re.fullmatch(r"oci/[a-z0-9]{32}", uid), "Unexpected ID")
        require(item["split"] == "train" and item["entry_point"] == "solve", "Unexpected role")
        fn = prepare(item["code"])
        header, spec = item["prompt"].split("\n")
        signature = item["code"].splitlines()[0].removeprefix("def ").removesuffix(":")
        require(header == f"Implement the Python function {signature}.", "Mismatched signature")
        require(not TOPIC_REVIEW.search(spec), f"Review needed: {uid}")
        source = item["source_prompt_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", source), "Malformed source hash")
        require(prompt_hash(spec) == item["spec_sha256"], "Spec hash mismatch")
        keys = {source, prompt_hash(spec), prompt_hash(item["prompt"])}
        require(keys.isdisjoint(prior_texts) and keys.isdisjoint(prompts), "Prompt collision")
        prompts.update(keys)
        shape, group = signatures(fn)
        require(item["body_shape_sha256"] == shape and item["group_sha256"] == group,
                "Fingerprint mismatch")
        require(body_hash(fn) not in prior_programs and shape not in prior_shapes and
                shape not in shapes, "Program collision")
        shapes.add(shape)
        kind = control_flow(fn)
        require(item["control_flow"] == kind and item["family"] == f"oci_{kind}", "Family mismatch")
        groups[group] += 1
        kinds[kind] += 1
        probes = item["cases"]
        distinct = len({json.dumps(x["args"]) for x in probes})
        require(3 <= distinct <= len(probes) <= 32, "Weak checks")
        require(evaluate(item["code"], probes)["passed"], "Failed guard")
        total += len(probes)
        repeated += distinct < len(probes)
        constant += len({json.dumps(x["expected"]) for x in probes}) == 1
    require(kinds == summary["kinds"] and total == summary["cases"]
            and len(groups) == summary["groups"], "Aggregate mismatch")
    return dict(n=len(data), sha256=sha, cases=total, groups=len(groups), max_group=max(groups.values()),
                families=kinds, single_expected_value=constant, repeated_inputs=repeated)


def seal(cache, audit):
    if audit["n"] < 512:
        raise ValueError("Too little data")
    marker = f"{audit['n']} {audit['sha256']}\n"
    dest = cache / "READY"
    if dest.exists():
        require(dest.read_text() == marker, "A different corpus is already marked ready")
        return
    tmp = cache / "READY.tmp"
    tmp.write_text(marker, encoding="ascii")
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--seal", action="store_true", help="Atomically mark verified local data ready")
    args = parser.parse_args()
    result = verify(args.cache)
    if args.seal:
        seal(args.cache, result)
    print(json.dumps(result, indent=2))
