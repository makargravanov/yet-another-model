"""Verify original train-only candidate choices, byte pins and target replay before fitting."""
import json
from pathlib import Path

import torch

from architecture.common import encode_pair, fingerprint, rows
from architecture.lex import Vocabulary
from architecture.models import parameter_count
from benchmark.evaluate import read_jsonl
from broad_mix.retrieval_prepare import NOTE
from .lanes import MARK, MARK_ID, PLAIN, SPLIT, MarkedVocabulary, build
from .run import ARCH_ENGINE, BASE, HOME, MIX, VAL, VOCAB, engine_id

STRICT = Path("benchmark/cache/oci_extended/broad-filtered.jsonl")
ORIGINAL = BASE / "extended-pair/expanded/mixed.jsonl"
TRAIN = BASE / "retrieval/train.jsonl"
DEVELOPMENT = {
    "broad": (BASE / "broad-val.jsonl", VAL),
    "mbpp": (Path("benchmark/cache/mbpp/val.jsonl"), BASE / "retrieval/mbpp-val.jsonl"),
}


def verify_hint(before, after, pool):
    selected = pool[after["retrieved_id"]]
    group = lambda r:r.get("group_sha256") or r.get("internal_group")
    if (selected["id"] == before["id"] or (group(before) and group(selected) == group(before))
            or after["prompt"] != before["prompt"] + NOTE + selected["code"]
            or before["id"] != after["id"] or before["code"] != after["code"]):
        raise ValueError("Unexpected candidate or mutation")
    if MARK in after["prompt"] or after["prompt"].count(NOTE) != 1:
        raise ValueError("Ambiguous lane boundary")


def inspect():
    torch.set_num_threads(1)
    pool = read_jsonl(STRICT)
    hints = read_jsonl(TRAIN)
    if len(pool) != 2707 or pool.keys() != hints.keys() or {r["split"] for r in pool.values()} != {"train"}:
        raise ValueError("Expected 2,707 training tasks")
    for uid,q in pool.items():
        verify_hint(q,hints[uid],pool)
    paths = [STRICT, TRAIN, MIX, ORIGINAL, VOCAB, Path("broad_mix/retrieval_prepare.py")]
    for unmarked,marked in DEVELOPMENT.values():
        paths.extend([unmarked,marked])
        original, with_hint = read_jsonl(unmarked), read_jsonl(marked)
        if original.keys() != with_hint.keys() or pool.keys() & original.keys():
            raise ValueError("Partition mismatch")
        if {r["split"] for r in original.values()} != {"val"}:
            raise ValueError("Only development partitions")
        for uid,q in original.items():
            verify_hint(q,with_hint[uid],pool)
    tokens = [r[k] for r in rows(VOCAB) for k in ("prompt","code")]
    v = MarkedVocabulary.fit(tokens,1024,symbols=8,arg_slots=4)
    previous = Vocabulary(v.tokens,8,4)
    clean, mixed = rows(ORIGINAL), rows(MIX)
    if len(clean) != len(mixed) or len(clean) != 12746:
        raise ValueError("Expected complete paired stream")
    nmarked = old_source = marked_source = count = 0
    for q,r in zip(clean,mixed):
        if q["id"] != r["id"] or q["code"] != r["code"] or q["split"] != r["split"] or r["split"] != "train":
            raise ValueError("Unpaired task")
        if "retrieved_id" in r:
            key = r["id"].split("/",2)[-1]
            if hints[key]["prompt"] != r["prompt"]:
                raise ValueError("Unexpected mixed source")
            verify_hint(q,r,pool)
            nmarked += 1
        elif q["prompt"] != r["prompt"] or NOTE in r["prompt"]:
            raise ValueError("Changed clean source")
        new_input,target = encode_pair(v,r)
        old_input,reference = encode_pair(previous,r)
        if not torch.equal(target,reference) or new_input.tolist().count(MARK_ID) != int("retrieved_id" in r):
            raise ValueError("Encoded target changed or delimiter was lost")
        old_source += len(old_input)
        marked_source += len(new_input)
        count += len(target) - 1
    torch.manual_seed(17)
    ordinary = build(PLAIN,len(v.tokens),128)
    torch.manual_seed(17)
    segmented = build(SPLIT,len(v.tokens),128)
    if any(not torch.equal(p,q) for p,q in zip(ordinary.parameters(),segmented.parameters())):
        raise ValueError("Unequal initial values")
    if not parameter_count(ordinary) == parameter_count(segmented) == 603366:
        raise ValueError("Parameter budget mismatch")
    return dict(seed=17, params=parameter_count(ordinary), identical_initial_values=True,
                engine_sha256=engine_id(), core_sha256=ARCH_ENGINE(), plan_sha256=fingerprint(HOME/"PLAN.md"),
                files={str(p):fingerprint(p) for p in paths},
                training_rows=len(mixed), hint_count=nmarked, old_source_tokens=old_source,
                paired_source_tokens=marked_source, unchanged_target_tokens=count,
                same_targets_verified=True, lexical_items=len(v.tokens), marker_id=MARK_ID)


if __name__ == "__main__":
    print(json.dumps(inspect(),indent=2))

