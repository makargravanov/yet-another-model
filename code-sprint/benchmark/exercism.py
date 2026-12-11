"""Small, strict Exercism auxiliary set; never import the upstream code or run its tests."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import re

from .evaluate import evaluate
from .exercism_cases import DETAILS, FIXTURES
from .natural import extract_examples, literal
from .natural_exclude import body_hash, digest, excluded_hashes, prompt_hash
from .natural_fetch import get

VERSION = "exercism-aux-v1"
PYTHON = "9853d10002896b26706defefb24407b8386afcda"
SPEC = "81954f93026566a011560c8ae3a9a58f18c6b0fd"
FILE_HASHES = "edd68900ded3e7f58c123e0be3adb0089d5b7d5d4ecb66e1cfc4a1dc1fa68ebc"
CACHE = Path(__file__).with_name("cache") / "exercism"
PRACTICE = {"leap": "leap_year", "isogram": "is_isogram", "raindrops": "convert"}


def paths():
    yield "LICENSE"
    yield "LICENSE.problem-specifications"
    for slug in FIXTURES:
        yield f"exercises/concept/{slug}/.meta/exemplar.py"
    for slug in PRACTICE:
        for name in (".meta/example.py", ".docs/instructions.md", f"{slug}_test.py"):
            yield f"exercises/practice/{slug}/{name}"


def retrieve(cache, offline):
    """Only these 19 short files; verify a single digest over all file names and SHA-256s."""
    def read(rel):
        path = cache / rel
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            url = f"https://raw.githubusercontent.com/exercism/python/{PYTHON}/{rel}"
            if rel == "LICENSE.problem-specifications":
                url = f"https://raw.githubusercontent.com/exercism/problem-specifications/{SPEC}/LICENSE"
            raw = get(url, 30_000)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return rel, hashlib.sha256(path.read_bytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = sorted(pool.map(read, paths()))
    if digest(json.dumps(hashes)) != FILE_HASHES:
        raise ValueError("Source digest mismatch")
    for rel in ("LICENSE", "LICENSE.problem-specifications"):
        if "MIT License" not in (cache / rel).read_text(encoding="utf-8"):
            raise ValueError("Unexpected license")


def assertions(text, function):
    """Recognize only direct self.assertEqual/Is(fn(literals), literal) syntax."""
    result = []
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.Call) or node.keywords or len(node.args) != 2:
            continue
        target = node.func
        if not (isinstance(target, ast.Attribute) and target.attr in {"assertEqual", "assertIs"}
                and isinstance(target.value, ast.Name) and target.value.id == "self"):
            continue
        candidate, expected = node.args
        if not (isinstance(candidate, ast.Call) and isinstance(candidate.func, ast.Name)
                and candidate.func.id == function and not candidate.keywords):
            continue
        # A nonliteral expected value or argument in a matched assertion is an error.
        result.append(dict(args=[literal(x) for x in candidate.args], expected=literal(expected)))
    return result


def concept_items(cache):
    for slug, fixtures in FIXTURES.items():
        name = f"exercises/concept/{slug}/.meta/exemplar.py"
        tree = ast.parse((cache / name).read_text(encoding="utf-8"))
        functions = {n.name: n for n in tree.body if type(n) is ast.FunctionDef}
        for entry, checks in fixtures.items():
            fn = functions[entry]
            doc = ast.get_docstring(fn)
            lead = " ".join(doc.split("\n\n")[0].split()).replace("Pac-Man", "the player")
            if entry in DETAILS:
                lead += " " + DETAILS[entry]
            cases = [dict(args=a, expected=b) for a, b in checks]
            direct = extract_examples(doc, entry)
            yield name, fn, lead, cases + direct, {"authored": len(checks), "docstring": len(direct)}


def practice_items(cache):
    for slug, entry in PRACTICE.items():
        base = f"exercises/practice/{slug}"
        name = f"{base}/.meta/example.py"
        tree = ast.parse((cache / name).read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if type(n) is ast.FunctionDef and n.name == entry)
        prompt = (cache / base / ".docs/instructions.md").read_text(encoding="utf-8")
        lead = re.split(r"## Examples|Examples of isograms", prompt)[0]
        lead = lead.removeprefix("# Instructions").strip().replace("**", "")
        tests = (cache / base / f"{slug}_test.py").read_text(encoding="utf-8")
        cases = assertions(tests, entry)
        yield name, fn, lead, cases, {"upstream_literal": len(cases)}


def candidate(source, fn, lead, cases, origins, exclusions, seen):
    """Rename only the entry point, omit its docstring, and check every selected case."""
    if len(cases) < 3 or len({json.dumps(c["args"]) for c in cases}) < 3:
        return None, "insufficient_cases"
    entry, fn = fn.name, copy.deepcopy(fn)
    fn.name = "solve"
    if ast.get_docstring(fn) is not None:
        fn.body = fn.body[1:]
    code = ast.unparse(fn)
    signature = code.splitlines()[0].removeprefix("def ").removesuffix(":")
    prompt = f"Implement the Python function {signature}.\n{lead}"
    text_hash, code_hash = prompt_hash(prompt), body_hash(fn)
    if (text_hash in exclusions[0] or prompt_hash(lead) in exclusions[0]
            or code_hash in exclusions[1]):
        return None, "holdout_fingerprint"
    if text_hash in seen[0] or code_hash in seen[1]:
        return None, "duplicate"
    result = evaluate(code, cases)
    if not result["passed"]:
        return None, result["status"]
    seen[0].add(text_hash)
    seen[1].add(code_hash)
    uid = digest(f"{VERSION}:{PYTHON}:{source}:{entry}")[:16]
    return dict(id=uid, family="exercism_" + source.split("/")[2], split="train",
                prompt=prompt, code=code, entry_point="solve", cases=cases, case_sources=origins,
                original_name=entry, source=source, check_status="pass"), "included"


def build(cache=CACHE, offline=False):
    retrieve(cache, offline)
    rejected_text, rejected_source, holdouts = excluded_hashes(cache, offline)
    seen = (set(), set())
    counts, origins, rows = Counter(), Counter(), []
    for item in (*concept_items(cache), *practice_items(cache)):
        row, reason = candidate(*item, (rejected_text, rejected_source), seen)
        counts[reason] += 1
        if row:
            origins.update(row["case_sources"])
            rows.append(row)
    counts.setdefault("holdout_fingerprint", 0)
    if len(rows) < 20:
        raise ValueError(f"Too few credible rows: {dict(counts)}; no corpus written")
    rows.sort(key=lambda r: r["id"])
    content = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    report = dict(version=VERSION, training_only=True, source_python=PYTHON,
                  problem_specification_license=SPEC, source_fingerprints_sha256=FILE_HASHES,
                  licenses=["LICENSE", "LICENSE.problem-specifications"], rows=len(rows),
                  cases=sum(origins.values()), case_sources=origins, statuses=counts,
                  modules=Counter(r["family"] for r in rows), excluded_reference_rows=holdouts,
                  checked_sha256=hashlib.sha256(content).hexdigest())
    (cache / "checked.jsonl").write_bytes(content)
    (cache / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    print(json.dumps(build(args.cache, args.offline), indent=2, sort_keys=True))
