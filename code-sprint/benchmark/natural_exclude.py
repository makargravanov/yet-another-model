"""Reference-only holdout hashes. No holdout row is returned to the trainer."""
from __future__ import annotations

import ast
import copy
import gzip
import hashlib
import json
from pathlib import Path
import re

from .natural_fetch import get

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_URL = ("https://raw.githubusercontent.com/openai/human-eval/"
              "b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz")
PUBLIC_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
VERSION = "natural-exclusion-v1"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def prompt_hash(prompt):
    return digest(" ".join(re.findall(r"[a-z0-9]+", prompt.casefold())))


def body_hash(function):
    """Remove local names and ignore signatures, comments, docstrings and layout."""
    fn = copy.deepcopy(function)
    if ast.get_docstring(fn) is not None:
        fn.body = fn.body[1:]
    names = {arg.arg: f"p{i}" for i, arg in enumerate(fn.args.args)}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.setdefault(node.id, f"v{len(names)}")
    names[fn.name] = "SELF"
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            node.id = names.get(node.id, node.id)
    return digest(ast.dump(ast.Module(body=fn.body, type_ignores=[])))


def public_fingerprints(cache, offline):
    """One-way, no prompt or source cache; verify the pinned archive before parsing."""
    path = cache / "public-fingerprints.json"
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["version"] == VERSION and info["source_sha256"] == PUBLIC_SHA256:
            return set(info["prompts"]), set(info["bodies"]), info["count"]
    if offline:
        raise FileNotFoundError(path)
    raw = get(PUBLIC_URL, 500_000)
    if hashlib.sha256(raw).hexdigest() != PUBLIC_SHA256:
        raise ValueError("HumanEval fingerprint source mismatch")
    prompts, bodies = set(), set()
    lines = gzip.decompress(raw).splitlines()
    for line in lines:
        row = json.loads(line)
        tree = ast.parse(row["prompt"] + row["canonical_solution"])
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == row["entry_point"])
        prompts.add(prompt_hash(row["prompt"]))
        prompts.add(prompt_hash(ast.get_docstring(fn) or ""))
        bodies.add(body_hash(fn))
    info = dict(version=VERSION, source_sha256=PUBLIC_SHA256, count=len(lines),
                prompts=sorted(prompts), bodies=sorted(bodies))
    path.write_text(json.dumps(info), encoding="utf-8")
    return prompts, bodies, len(lines)


def excluded_hashes(cache, offline):
    """Fail closed: generate the synthetic suites and independent audit first."""
    prompts, bodies, public_count = public_fingerprints(cache, offline)
    counts = {"public_humaneval_references": public_count}
    files = [ROOT / "benchmark" / base / f"{split}.jsonl"
             for base in ("data", "rich/data") for split in ("val", "test")]
    files.append(ROOT / "benchmark/cache/human-style.jsonl")
    for path in files:
        count = 0
        with path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                if record["split"] not in ("val", "test", "external"):
                    raise ValueError(f"Unexpected partition in {path.name}")
                prompts.add(prompt_hash(record["prompt"]))
                bodies.add(body_hash(ast.parse(record["code"]).body[0]))
                count += 1
        counts[str(path.relative_to(ROOT))] = count
    return prompts, bodies, counts
