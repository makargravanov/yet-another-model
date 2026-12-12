"""Bounded train-only extension of OpenCodeInstruct: same revision, shards 3–10."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from broad_mix.prepare import group_key
from .evaluate import read_jsonl
from .guard import prepare
from .mbpp_fetch import CACHE as MBPP_CACHE
from .natural_exclude import ROOT, body_hash, prompt_hash
from .oci import VERSION, extract, references, signatures
from .oci_audit import CORPUS_PIN, TOPIC_REVIEW, require
from .oci_source import BASE, CACHE, REV, candidates, notices, verify

EXT = CACHE.parent / "oci_extended"
BROAD = ROOT / "broad_mix" / "cache"
FROZEN = {
    CACHE / "checked.jsonl": CORPUS_PIN,
    BROAD / "broad-train.jsonl": "f580472780454e408d60132c74e59fedde169b70b160612cdc4d70314b849ca3",
    BROAD / "broad-val.jsonl": "ae12fbbb3fc30063f9ec77c0c67354024d6cdc53c25441db55a207774a22209f",
}
PINS = {
    3: (118088378, "19aed4cc15ea04b3e9d842cb5bed9222fd4b0b84d59a206d4768642a27a82046"),
    4: (118220482, "f25821f82620fa5687d914e20c5ced9639618597f8312b2839ab9fabc1ff6916"),
    5: (117103252, "c60c3fd7160709a0ac6a3e23ff9d1fe8ff3d8810b1fea12d61741ca6710bd3bd"),
    6: (120968358, "0d75dcebe8848f719c1feee7ec73752359a2e22a97596f86928462ea4cf75210"),
    7: (113867035, "2839de0d6c4d1691710dbc63f43cd816e7c02a943f8e2c07087bbf5fa26172ce"),
    8: (121029590, "068b8d894e8a4c4ac98c50eb47677fa457a316481ca9e9fb35957c8a065cd0e3"),
    9: (127106336, "c68c0fd487bdbfffef143ce898cc4af4f1dcae411099917d61484e7e47d331b7"),
    10: (132511783, "c887eb84ebc90ff8b16db7f896d5b3386e4f315fea1ee7c97feece19da288ac7"),
}


def shard(cache, number, offline, wait_seconds):
    size, expected = PINS[number]
    path = cache / f"train-{number:05d}-of-00050.parquet"
    if offline and wait_seconds:
        deadline = time.monotonic() + wait_seconds
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(2)
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        # One bounded request per shard. Never substitute another revision.
        req = Request(f"{BASE}/resolve/{REV}/data/{path.name}",
                      headers={"User-Agent": "yam-code-sprint-training-data"})
        tmp = path.with_suffix(".partial")
        with urlopen(req, timeout=120) as response, tmp.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                if file.tell() + len(chunk) > size:
                    raise ValueError("Oversize download")
                file.write(chunk)
        verify(tmp, size, expected)
        tmp.replace(path)
    else:
        verify(path, size, expected)
    return path


def rows_for(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == FROZEN[path], "Input pin mismatch")
    return list(read_jsonl(path).values())


def keys(row):
    """Prompt forms, exact normalized body, original fine group and coarser skeleton."""
    fn = prepare(row["code"])
    texts = {prompt_hash(row["prompt"]), prompt_hash(row["prompt"].partition("\n")[2])}
    if "source_prompt_sha256" in row:
        texts.add(row["source_prompt_sha256"])
    return texts, body_hash(fn), group_key(row["code"]), signatures(fn)[1]


class Holdout:
    def __init__(self, dev):
        self.ids, self.prompts, self.bodies, self.fine, self.coarse = (set() for _ in range(5))
        for row in dev:
            texts, body, fine, coarse = keys(row)
            require(row["split"] == "val" and row["internal_group"] == fine
                    and row["group_sha256"] == coarse, "Bad frozen holdout")
            self.ids.add(row["id"])
            self.prompts.update(texts)
            self.bodies.add(body)
            self.fine.add(fine)
            self.coarse.add(coarse)

    def collisions(self, row):
        texts, body, fine, coarse = keys(row)
        checks = dict(id=row["id"] in self.ids, text=not self.prompts.isdisjoint(texts),
                      body=body in self.bodies, fine=fine in self.fine, coarse=coarse in self.coarse)
        return [k for k, hit in checks.items() if hit]


def baseline():
    original = rows_for(CACHE / "checked.jsonl")
    train = rows_for(BROAD / "broad-train.jsonl")
    dev = rows_for(BROAD / "broad-val.jsonl")
    holdout = Holdout(dev)
    require(len(dev) == 128 and len(original) == 1233 and len(train) == 1169, "Wrong split")
    require(all(row["split"] == "train" for row in train), "Non-train record")
    source_ids = {row["id"] for row in original}
    train_ids = {row["id"] for row in train if row["id"].startswith("oci/")}
    require(source_ids == train_ids | holdout.ids and not train_ids & holdout.ids, "Split drift")
    kept, denied = [], Counter()
    for row in train:
        hits = holdout.collisions(row)
        if hits:
            for hit in hits:
                denied[row["id"].partition("/")[0] + ":" + hit] += 1
        else:
            kept.append(row)
    return original, kept, holdout, denied


def prior_keys(original):
    seen = (set(), set(), set())
    for row in original:
        seen[0].update((row["source_prompt_sha256"], row["spec_sha256"], prompt_hash(row["prompt"])))
        seen[1].add(row["body_shape_sha256"])
        seen[2].add(row["id"].removeprefix("oci/"))
    return seen


def supplement(source, blocked, seen, holdout):
    items, counts = [], Counter()
    for candidate in candidates(source):
        row, reason = extract(candidate, blocked, seen)
        if not row:
            counts[reason] += 1
            continue
        hits = holdout.collisions(row)
        if hits:
            counts["broad128_" + hits[0]] += 1
        elif TOPIC_REVIEW.search(row["prompt"].partition("\n")[2]):
            counts["review_excluded"] += 1
        else:
            items.append(row)
            counts["included"] += 1
    return items, counts


def emit(cache, name, rows):
    raw = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    file = cache / (name + ".jsonl")
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(file)
    return dict(n=len(rows), sha256=hashlib.sha256(raw).hexdigest(),
                cases=sum(len(item["cases"]) for item in rows),
                families=Counter(item["family"] for item in rows))


def generate(cache=EXT, offline=False, wait_seconds=0, through=10):
    require(through in PINS and sum(s for s, _ in PINS.values()) < 10**9, "Shard cap")
    require(cache.resolve() not in (CACHE.resolve(), BROAD.resolve(), MBPP_CACHE.resolve()),
            "Use a separate extension directory")
    require(not (cache / "READY").exists(), "Already sealed")
    cache.mkdir(parents=True, exist_ok=True)
    card = cache / "README.md"
    if card.exists():
        require(card.read_bytes() == (CACHE / "README.md").read_bytes(), "Unexpected destination")
    else:
        card.write_bytes((CACHE / "README.md").read_bytes())
    notices(cache, offline=True)
    (cache / "MBPP-ATTRIBUTION.txt").write_bytes((MBPP_CACHE / "ATTRIBUTION.txt").read_bytes())
    original, paired, holdout, denied = baseline()
    seen = prior_keys(original)
    blocked, previous = references()
    supplemental, report = [], []
    for i in range(3, through + 1):
        path = shard(cache, i, offline, wait_seconds)
        items, counts = supplement(path, blocked, seen, holdout)
        supplemental.extend(items)
        report.append(dict(number=i, size=PINS[i][0], sha256=PINS[i][1], counts=counts))
        print(f"Shard {i}: new {len(items)}, cumulative {len(supplemental)}, "
              f"coarse excluded {counts['broad128_coarse']}", flush=True)
    outputs = {
        # The first file has holdout rows: for lineage verification ONLY.
        "checked": original + supplemental,
        "extra": supplemental,
        "train": [row for row in paired if row["id"].startswith("oci/")] + supplemental,
        "original-filtered": paired,
        "broad-filtered": paired + supplemental,
    }
    meta = dict(parent_version=VERSION, source_rev=REV, shards=report,
                inputs={p.name: v for p, v in FROZEN.items()}, prior_sources=previous,
                original_filter_counts=denied, original_fine=len(holdout.fine),
                original_coarse=len(holdout.coarse),
                files={name: emit(cache, name, rows) for name, rows in outputs.items()})
    (cache / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to await a local pinned input")
    parser.add_argument("--through", type=int, default=10, choices=PINS)
    parser.add_argument("--cache", type=Path, default=EXT)
    args = parser.parse_args()
    generate(args.cache, args.offline, args.wait, args.through)
