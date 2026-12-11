"""Fixed, training-source-only split and replacement experiment. No external test readers."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil

from benchmark.evaluate import evaluate, read_jsonl
from benchmark.natural_exclude import body_hash, prompt_hash
import ast


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(__file__).with_name("cache")
COMBINED = ROOT / "combined/cache"
SOURCES = ROOT / "benchmark/cache"
INPUTS = {
    "natural": "0cb1b7c146f6729b636ac56d1bf7ea85ff75216a5271a191461efeccdbba1741",
    "exercism": "67d1592342917b2dc2dc40460157cb631a832fe7138e6c7c1214c2ab5f72c767",
}
BASE_SHA = "13501d4452794d2ede4b032ade3526c18628826a6ae4629c3112376589ae4d9d"
VAL_SHA = "1373297624689dec5efdac4a0eac2c2cf45340e5075acb8f154fcd7d73d92241"
VAL_GROUPS = {"natural": 2, "exercism": 3}
VERSION = "natural-aux-group-v1"
DOSE = 0.02
TRAIN_SEED = 17
REPLACEMENT_SEED = 170091
ORDER_SEED = 170092


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def group_key(row):
    # One module per exercise on Exercism; one original .py source on TheAlgorithms.
    name = row["source"]
    if name.startswith("exercises/"):
        name = "/".join(name.split("/")[:3])
    return row["dataset"] + ":" + name


def rank(name):
    return hashlib.sha256((VERSION + ":" + name).encode()).digest()


def split(rows):
    held = set()
    for data, n in VAL_GROUPS.items():
        keys = {group_key(r) for r in rows if r["dataset"] == data}
        require(len(keys) > n, "Not enough distinct source groups")
        held.update(sorted(keys, key=rank)[:n])
    train = [r for r in rows if group_key(r) not in held]
    val = [dict(r, split="val") for r in rows if group_key(r) in held]
    return train, val


def checked_sources():
    rows = []
    for name, sha in INPUTS.items():
        path = SOURCES / name / "checked.jsonl"
        require(fingerprint(path) == sha, f"Source changed: {name}")
        for row in read_jsonl(path).values():
            require(row["split"] == "train" and row["check_status"] == "pass", "Not checked train data")
            require(evaluate(row["code"], row["cases"])["passed"], "Reference check failed")
            rows.append(dict(row, dataset=name, suite="natural"))
    require(len(rows) == 31 and len({r["id"] for r in rows}) == 31, "Unexpected source size")
    return rows


def verify_holds(base, train, val):
    require(not {group_key(r) for r in train} & {group_key(r) for r in val}, "Group leak")
    protected_codes = {body_hash(ast.parse(r["code"]).body[0]) for r in val}
    protected_prompts = {prompt_hash(r["prompt"]) for r in val}
    protected_ids = {r["id"] for r in val}
    for r in base + train:
        require(r["split"] == "train" and r["id"] not in protected_ids, "ID leak")
        require(prompt_hash(r["prompt"]) not in protected_prompts, "Prompt leak")
        require(body_hash(ast.parse(r["code"]).body[0]) not in protected_codes, "Reference leak")


def replace(base, train):
    dose = round(len(base) * DOSE)
    locations = random.Random(REPLACEMENT_SEED).sample(range(len(base)), dose)
    rng = random.Random(ORDER_SEED)
    order = []
    while len(order) < dose:
        order.extend(rng.sample(train, len(train)))
    mixed = list(base)
    for i, index in enumerate(locations):
        src = order[i]
        mixed[index] = dict(src, id=f"aux-{i}-{src['id']}", original_id=src["id"])
    return mixed, locations


def write(name, rows):
    path = CACHE / name
    raw = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    path.write_text(raw, encoding="utf-8")
    return dict(n=len(rows), sha256=fingerprint(path))


def build():
    require(fingerprint(COMBINED / "train.jsonl") == BASE_SHA, "Unexpected base training set")
    require(fingerprint(COMBINED / "val.jsonl") == VAL_SHA, "Unexpected synthetic validation set")
    base = list(read_jsonl(COMBINED / "train.jsonl").values())
    train, val = split(checked_sources())
    verify_holds(base, train, val)
    mixed, locations = replace(base, train)
    CACHE.mkdir(parents=True, exist_ok=True)
    for src, dst in (("natural/LICENSE.md", "TheAlgorithms-LICENSE.md"),
                     ("exercism/LICENSE", "Exercism-Python-LICENSE"),
                     ("exercism/LICENSE.problem-specifications", "Exercism-Spec-LICENSE")):
        shutil.copyfile(SOURCES / src, CACHE / dst)
    copies = Counter(row["original_id"] for row in mixed if row.get("suite") == "natural")
    require(set(copies) == {r["id"] for r in train}, "Unexpected repetition mix")
    summary = dict(version=VERSION, train_seed=TRAIN_SEED, replacement_seed=REPLACEMENT_SEED,
                   repetition_seed=ORDER_SEED, source_digests=INPUTS, base=BASE_SHA, validation=VAL_SHA,
                   original_count=len(base), replacements=len(locations), fraction=len(locations)/len(base),
                   removed_suites=Counter(base[i]["suite"] for i in locations),
                   train_groups=len({group_key(r) for r in train}),
                   val_groups=len({group_key(r) for r in val}),
                   val_sources=Counter(r["dataset"] for r in val),
                   copies_per_item=Counter(copies.values()),
                   natural=write("natural-train.jsonl", train),
                   internal=write("internal-val.jsonl", val),
                   vocabulary=write("vocab.jsonl", base + train),
                   treatment=write("mixed-independent.jsonl", mixed))
    (CACHE / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    build()
