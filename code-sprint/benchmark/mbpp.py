"""Pin a strict, statically selected MBPP subset. Not an official MBPP score."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import textwrap
import warnings

from .evaluate import evaluate
from .mbpp_fetch import CACHE, CARD_REV, FILES, SOURCE_REV, retrieve
from .natural import literal
from .natural_exclude import ROOT, body_hash, excluded_hashes, prompt_hash


VERSION = "mbpp-direct-v1"
PARTITIONS = {
    "prompt": range(1, 11),
    "test": range(11, 511),
    "val": range(511, 601),
    "train": range(601, 975),
}
EXCLUDE_TOPICS = re.compile(
    r"\b(?:exploit|malware|weapon|password|credential|vulnerability|payload|shellcode)\b", re.I)


def parse(text):
    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError("outside parser bounds")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(textwrap.dedent(text).strip())


def direct(node, name):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == name and not node.keywords)


def assertion(text, name):
    """Single exact equality (either side), boolean assertion or identity with bool/None."""
    suite = parse(text)
    if len(suite.body) != 1 or not isinstance(suite.body[0], ast.Assert):
        raise ValueError("not a single assertion")
    expr = suite.body[0].test
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and type(expr.ops[0]) in (ast.Eq, ast.Is):
        a, b = expr.left, expr.comparators[0]
        if direct(a, name):
            call, value = a, literal(b)
        elif direct(b, name):
            call, value = b, literal(a)
        else:
            raise ValueError("no direct literal assertion")
        if type(expr.ops[0]) is ast.Is and not (type(value) is bool or value is None):
            raise ValueError("unsupported identity semantics")
    elif direct(expr, name):
        call, value = expr, True
    elif isinstance(expr, ast.UnaryOp) and type(expr.op) is ast.Not and direct(expr.operand, name):
        call, value = expr.operand, False
    else:
        raise ValueError("unsupported assertion")
    return dict(args=[literal(x) for x in call.args], expected=value)


def normalized(fn):
    """Retain the algorithm as-is. The single entry is renamed, not inlined."""
    fn = copy.deepcopy(fn)
    if fn.name != "solve" and any(isinstance(n, ast.Name) and n.id in (fn.name, "solve")
                                  for n in ast.walk(fn)):
        raise ValueError("renaming would change lookup")
    if ast.get_docstring(fn) is not None:
        fn.body = fn.body[1:]
    if not fn.body:
        raise ValueError("empty body")
    fn.name = "solve"
    return ast.unparse(fn)


def prior_hashes(cache, offline):
    """Hold only hashes of prior evaluation resources, never copies in training rows."""
    texts, programs, counts = excluded_hashes(cache, offline)
    # Synthetic repairs share canonical target programs with the pipeline tasks.
    for rel in ("data/train.jsonl", "rich/data/train.jsonl", "cache/natural/checked.jsonl",
                "cache/exercism/checked.jsonl"):
        path = ROOT / "benchmark" / rel
        n = 0
        with path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                if record["split"] != "train":
                    raise ValueError("Unexpected prior source partition")
                texts.add(prompt_hash(record["prompt"]))
                programs.add(body_hash(parse(record["code"]).body[0]))
                n += 1
        counts["benchmark/" + rel] = n
    return texts, programs, counts


def raw_hashes(row):
    """Block source overlaps even with otherwise ineligible earlier partitions."""
    texts = {prompt_hash(row["text"])}
    bodies = set()
    try:
        module = parse(row["code"])
        for node in module.body:
            if isinstance(node, ast.FunctionDef):
                bodies.add(body_hash(node))
    except (SyntaxError, ValueError, RecursionError):
        pass
    return texts, bodies


def extract(row, split, blocked, seen):
    task_id = row["task_id"]
    if split not in ("train", "val", "test") or task_id not in PARTITIONS[split]:
        raise ValueError("Refusing to mix MBPP partitions")
    if EXCLUDE_TOPICS.search(row["text"]):
        return None, "outside_scope"
    if row["test_setup_code"].strip():
        return None, "test_setup"
    try:
        tree = parse(row["code"])
    except (SyntaxError, ValueError, RecursionError):
        return None, "source_syntax"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None, "nonstandalone"
    fn = tree.body[0]
    try:
        code = normalized(fn)
    except ValueError:
        return None, "name_dependency"
    if len(row["test_list"]) != 3:
        return None, "test_count"
    try:
        cases = [assertion(src, fn.name) for src in row["test_list"]]
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return None, "nonliteral_assertions"
    if len({json.dumps(c["args"]) for c in cases}) != 3:
        return None, "duplicate_inputs"
    verdict = evaluate(code, cases)
    if not verdict["passed"]:
        return None, "reference_" + verdict["status"]
    signature = code.splitlines()[0].removeprefix("def ").removesuffix(":")
    prompt = f"Implement the Python function {signature}.\n{row['text'].strip()}"
    text_key, code_key = prompt_hash(row["text"]), body_hash(fn)
    if text_key in blocked[0] or prompt_hash(prompt) in blocked[0] or code_key in blocked[1]:
        return None, "prior_or_cross_partition_overlap"
    if text_key in seen[0] or code_key in seen[1]:
        return None, "within_partition_duplicate"
    seen[0].add(text_key)
    seen[1].add(code_key)
    return dict(id=f"mbpp/{task_id}", task_id=task_id, prompt=prompt, code=code, cases=cases,
                entry_point="solve", family="mbpp_direct", split=split,
                official_split="validation" if split == "val" else split), "included"


def build(cache=CACHE, offline=False):
    source = retrieve(cache, offline)
    rows = [json.loads(line) for line in source.read_bytes().splitlines() if line.strip()]
    index = {r["task_id"]: r for r in rows}
    if set(index) != set(range(1, 975)) or len(rows) != len(index):
        raise ValueError("Expected 974 distinct MBPP task IDs")
    texts, codes, audits = prior_hashes(cache, offline)
    report = dict(version=VERSION, source_commit=SOURCE_REV, card_revision=CARD_REV,
                  source_sha256=FILES["mbpp.jsonl"][1], license="CC BY 4.0, see ATTRIBUTION.txt",
                  excluded_reference_rows=audits, partitions={})
    # Holdouts are fixed before training candidates are considered. No labels from
    # an earlier partition enter a later one; only blocking fingerprints carry over.
    for split, ids in PARTITIONS.items():
        seen = (set(), set())
        output, statuses = [], Counter()
        for task_id in ids:
            row = index[task_id]
            if split == "prompt":
                statuses["excluded_prompt"] += 1
                continue
            candidate, reason = extract(row, split, (texts, codes), seen)
            statuses[reason] += 1
            if candidate:
                output.append(candidate)
        split_info = dict(original=len(ids), included=len(output), counts=statuses,
                          ignored_optional_challenges=sum(len(index[i]["challenge_test_list"]) for i in ids))
        if split != "prompt":
            content = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in output).encode()
            (cache / (split + ".jsonl")).write_bytes(content)
            split_info.update(sha256=hashlib.sha256(content).hexdigest(),
                              ids=[r["task_id"] for r in output])
        report["partitions"][split] = split_info
        for task_id in ids:
            t, c = raw_hashes(index[task_id])
            texts.update(t)
            codes.update(c)
    (cache / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    metadata = build(args.cache, args.offline)
    for info in metadata["partitions"].values():
        info.pop("ids", None)
    print(json.dumps(metadata, indent=2, sort_keys=True))
