"""Generate and validate the sealed audit offline. No prediction or training path."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from benchmark.evaluate import evaluate, same_value
from benchmark.guard import prepare
from benchmark.natural_exclude import ROOT, body_hash, prompt_hash
from benchmark.oci import references
from . import billing, records, text, timeline

HERE = Path(__file__).parent
CACHE = HERE / "cache"
FROZEN = HERE / "frozen.json"
GROUPS = {"billing": billing.TASKS, "records": records.TASKS,
          "text": text.TASKS, "timeline": timeline.TASKS}
PAIR_NAMES = {"catalog", "attendance", "quotes", "shipping"}
ADDITIONAL = {
    "human-style.jsonl": ("755a063e6911224aab6a98f340fc9dc5db51fa92a078fc80c051c1978dd00232", 24),
    "oci_extended/checked.jsonl": ("c04f72f4ec2c18de83686ffe43d6b9f898a89dbefa99bba0307ece94c49710fd", 2849),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prior():
    # The existing one-way filter requires the pinned earlier local caches.
    # No held-out predictions are inputs. Never auto-download missing sources.
    (texts, programs, _), source_counts = references()
    require(source_counts["mbpp_all_raw"] == 974, "Missing MBPP fingerprints")
    for rel, (expected, count) in ADDITIONAL.items():
        raw = (ROOT / "benchmark" / "cache" / rel).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, "Prior audit changed")
        lines = raw.splitlines()
        require(len(lines) == count, "Missing source rows")
        for line in lines:
            item = json.loads(line)
            for s in (item["prompt"], item["prompt"].partition("\n")[2]):
                if s:
                    texts.add(prompt_hash(s))
            if "source_prompt_sha256" in item:
                texts.add(item["source_prompt_sha256"])
                texts.add(item["spec_sha256"])
            programs.add(body_hash(ast.parse(item["code"]).body[0]))
    return texts, programs


def rows():
    return sorted((task.row(family) for family, tasks in GROUPS.items() for task in tasks),
                  key=lambda r: r["id"])


def prompts_only(tasks):
    return [{k: row[k] for k in ("id", "entry_point", "prompt")} for row in tasks]


def check_pair(left, right):
    require(left["family"] == right["family"] and left["prompt"] != right["prompt"],
            "Invalid pair")
    require(left["code"].splitlines()[0] == right["code"].splitlines()[0], "Signature mismatch")
    a, b = left["cases"], right["cases"]
    require([c["args"] for c in a] == [c["args"] for c in b], "Pair probes differ")
    changed = sum(not same_value(x["expected"], y["expected"]) for x, y in zip(a, b))
    require(3 <= changed < len(a), "Pair must distinguish the rule and have control inputs")
    for code, cases in ((left["code"], b), (right["code"], a)):
        verdict = evaluate(code, cases)
        require(verdict["status"] == "wrong" and verdict["n_passed"] == len(a) - changed,
                "Swapped variant should fail only the discriminating cases")
    return changed


def audit(tasks, blocked):
    ids, groups, families = set(), defaultdict(list), Counter()
    seen_texts, seen_bodies = set(), set()
    for task in tasks:
        uid = task["id"]
        require(uid not in ids and task["split"] == "external", "ID or role error")
        ids.add(uid)
        families[task["family"]] += 1
        groups[task["group"]].append(task)
        require(task["paired"] == (task["group"] in PAIR_NAMES), "Pair ID mismatch")
        require(task["entry_point"] == "solve", "Unexpected callable")
        code, cases = task["code"], task["cases"]
        fn = prepare(code)
        head, prose = task["prompt"].split("\n")
        signature = code.splitlines()[0].removeprefix("def ").removesuffix(":")
        require(head == f"Implement the Python function {signature}.", "Mismatched signature")
        require("assert" not in prose and ">>>" not in prose, "Test hint in prompt")
        texts = {prompt_hash(task["prompt"]), prompt_hash(prose)}
        program = body_hash(fn)
        require(texts.isdisjoint(blocked[0]) and program not in blocked[1], "Prior overlap")
        require(texts.isdisjoint(seen_texts) and program not in seen_bodies, "Duplicate task")
        seen_texts.update(texts)
        seen_bodies.add(program)
        require(8 <= len(cases) <= 12, "Unexpected probe count")
        require(len({json.dumps(x["args"]) for x in cases}) == len(cases), "Duplicate input")
        require(len({json.dumps(x["expected"]) for x in cases}) >= 2, "Constant answers")
        require(evaluate(code, cases, task["entry_point"])["passed"], "Failed guarded reference")
    require(families == {family: 10 for family in GROUPS}, "Task mix changed")
    for key, items in groups.items():
        require(len(items) == (2 if key in PAIR_NAMES else 1), "Group size mismatch")
    return dict(n=len(tasks), groups=len(groups), families=families,
                cases=sum(len(r["cases"]) for r in tasks),
                pair_disagreements={name: check_pair(*groups[name]) for name in sorted(PAIR_NAMES)})


def serialize(records):
    return "".join(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n"
                   for r in records).encode()


def verified_artifacts():
    tasks = json.loads(json.dumps(rows()))
    facts = audit(tasks, prior())
    artifacts = {"tasks.jsonl": serialize(tasks), "prompts.jsonl": serialize(prompts_only(tasks))}
    facts.update(version="work-v1", role="sealed-external-only",
                 normalized_overlaps=dict(prompt=0, body=0),
                 source_rows=dict(mbpp=974, oci=2849, utility=24),
                 sha256={k: hashlib.sha256(v).hexdigest() for k, v in artifacts.items()})
    return facts, artifacts


def freeze(cache=CACHE):
    facts, artifacts = verified_artifacts()
    require(facts == json.loads(FROZEN.read_text()), "Frozen audit differs")
    cache.mkdir(parents=True, exist_ok=True)
    ready = cache / "READY"
    marker = f"{facts['n']} {facts['sha256']['tasks.jsonl']}\n".encode()
    for name, raw in [*artifacts.items(), ("READY", marker)]:
        path = cache / name
        if path.exists():
            require(path.read_bytes() == raw, "Do not overwrite a changed audit")
            continue
        temp = cache / (name + ".tmp")
        temp.write_bytes(raw)
        temp.replace(path)
    return facts
