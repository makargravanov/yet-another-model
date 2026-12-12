"""Audit successful dev generations, not just reference programs, against training outputs.

A candidate can solve a held-out reference via a different program that *is*
in training. This diagnosis is post-generation and cannot change the answers.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from architecture.common import fingerprint
from benchmark.evaluate import evaluate, individual, read_jsonl
from broad_mix.prepare import group_key
from broad_mix.stress import add_cases, key
from .audit import BASELINE, MIX, STUDY


def load_tasks(path, split):
    tasks = read_jsonl(path)
    if {r.get("split") for r in tasks.values()} != {split}:
        raise ValueError(f"{path}: expected only {split} rows")
    return tasks


def train_index(tasks):
    """Match the holdout's identifier/literal normalization, on mixed training rows."""
    codes = {r["code"].rstrip() for r in tasks.values()}
    prompts = {r["prompt"] for r in tasks.values()}
    return codes, {group_key(c) for c in codes}, prompts


def compare(tasks, predictions, probes, index):
    codes, shapes, prompts = index
    if predictions.keys() != tasks.keys():
        raise ValueError("unexpected prediction IDs")
    entries = {}
    seen = set()
    for result in individual(tasks, predictions):
        if not result["passed"]:
            continue
        uid = result["id"]
        gen, row = predictions[uid]["code"], tasks[uid]
        seen.add(gen.rstrip())
        extra = probes[uid]
        if not extra:
            raise ValueError("no probes for a passed task; cannot compare survival")
        entries[uid] = dict(train_code=gen.rstrip() in codes, train_shape=group_key(gen) in shapes,
                            train_prompt=row["prompt"] in prompts, exact_reference=result["exact"],
                            probe_count=len(extra),
                            survived=evaluate(gen, extra, row.get("entry_point", "solve"))["passed"])

    def counts(records):
        counts = Counter(k for record in records for k, v in record.items() if v is True)
        return dict(n=len(records), train_code=counts["train_code"], train_shape=counts["train_shape"],
                    train_prompt=counts["train_prompt"], outside_shape=len(records) - counts["train_shape"],
                    exact_reference=counts["exact_reference"])

    return dict(passed=counts(list(entries.values())), distinct_passed_code=len(seen),
                passed_extra=counts([r for r in entries.values() if r["survived"]]),
                ids=entries)


def analyze(roots):
    train, val = MIX / "mixed.jsonl", Path("broad_mix/cache/broad-val.jsonl")
    tasks = load_tasks(val, "val")
    index = train_index(load_tasks(train, "train"))
    extra = {uid: add_cases(row) for uid, row in tasks.items()}
    models = {}
    for folder in roots:
        cfg = json.loads((folder / "config.json").read_text())
        if cfg["fingerprints"]["train"] != fingerprint(train) or cfg["fingerprints"]["val"] != fingerprint(val):
            raise ValueError("train/validation mismatch")
        if folder.name in models:
            raise ValueError("model names must be distinct")
        path = folder / "broad-val.jsonl"
        data = compare(tasks, read_jsonl(path), extra, index)
        models[folder.name] = dict(predictions_sha256=fingerprint(path), **data)
    return dict(train_sha256=fingerprint(train), val_sha256=fingerprint(val),
                probes_sha256=sha256(key(extra).encode()).hexdigest(),
                n_probes=sum(map(len, extra.values())), n_dev=len(tasks),
                references_with_train_shape=sum(group_key(t["code"]) in index[1] for t in tasks.values()),
                models=models)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("prior/broad/overlap.json"))
    parser.add_argument("roots", nargs="*", type=Path,
                        default=[BASELINE, STUDY / "lexical", STUDY / "shuffled"])
    args = parser.parse_args()
    study = analyze(args.roots)
    args.out.write_text(json.dumps(study, indent=2) + "\n")
    for mode, data in study["models"].items():
        print(mode, data["passed"], "after probes", data["passed_extra"])
