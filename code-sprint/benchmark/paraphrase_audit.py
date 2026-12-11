"""Read-only overlap checks for a finished training artifact. No prompt generation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def fingerprints(path, partition, n):
    ids, prompts, phrases = set(), set(), set()
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if row["split"] != partition or row["id"] in ids:
            raise ValueError(f"Unexpected split/duplicate id in {path}")
        ids.add(row["id"])
        tokens = re.findall(r"[a-z]+|\d+", row["prompt"].casefold())
        prompts.add(sha256(" ".join(tokens).encode()).digest())
        for i in range(len(tokens) - n + 1):
            phrases.add(sha256(" ".join(tokens[i:i+n]).encode()).digest())
    return ids, prompts, phrases


def audit(data, candidate):
    report = {"artifact_sha256": sha256(candidate.read_bytes()).hexdigest()}
    for n in (4, 6, 8):
        source_ids, _, old = fingerprints(data / "train.jsonl", "train", n)
        ids, prompts, new = fingerprints(candidate, "train", n)
        if source_ids != ids:
            raise ValueError("Different training IDs")
        for split in ("val", "test"):
            held_ids, held_prompts, held = fingerprints(data / f"{split}.jsonl", split, n)
            check = report.setdefault(split, dict(n=len(held_ids), repeated_ids=len(ids & held_ids),
                                                  repeated_prompts=len(prompts & held_prompts)))
            check[f"new_holdout_only_{n}grams"] = len((new - old) & held)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data"))
    parser.add_argument("--candidate", type=Path,
                        default=Path(__file__).with_name("cache") / "paraphrase" / "train.jsonl")
    args = parser.parse_args()
    report = audit(args.data, args.candidate)
    print(json.dumps(report, indent=2, sort_keys=True))
    for split in ("val", "test"):
        if any(value for k, value in report[split].items() if k != "n"):
            raise SystemExit("Flagged potential overlap; do not treat as a clean control.")


if __name__ == "__main__":
    main()
