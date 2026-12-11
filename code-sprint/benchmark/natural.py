"""Harvest training-only standalone utilities from pinned MIT sources, never importing them."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import doctest
import hashlib
import json
from pathlib import Path
import re

from architecture.lex import LEXEME
from .evaluate import evaluate
from .guard import bounded
from .natural_exclude import body_hash, digest, excluded_hashes, prompt_hash
from .natural_fetch import CACHE, LICENSE_GIT_SHA1, REVISION, SOURCES_DIGEST, fetch, materialize, pinned

VERSION = "natural-aux-v1"
BUILTINS = frozenset("""
    abs all any bin bool chr dict divmod enumerate filter float hex int isinstance len list
    map max min oct ord pow range reversed round set sorted str sum tuple type zip
    ValueError IndexError TypeError ZeroDivisionError AssertionError
""".split())
METHODS = frozenset("""
    append capitalize clear copy count endswith extend find get index insert isalpha isascii
    isdigit islower isnumeric isspace isupper items join keys lower lstrip pop remove replace
    reverse rfind rstrip sort split startswith strip upper values add setdefault
""".split())
FORBIDDEN = (ast.Import, ast.ImportFrom, ast.With, ast.Try, ast.AsyncFunctionDef,
             ast.Lambda, ast.ClassDef, ast.Nonlocal, ast.Global, ast.Delete, ast.Yield,
             ast.YieldFrom, ast.AsyncFor, ast.AsyncWith, ast.Await)
STOP = re.compile(r"^(?:>>>|[#:>]|https?://|(?:example|examples|args|arguments|parameters|"
                  r"returns|raises|tests|time complexity|space complexity|references)\b\s*:?\s*$)", re.I)
CONTEST = re.compile(r"leet.?co?d|leetcdoe|hackerrank|project\W*euler|codeforces|human.?eval|"
                     r"mbpp|codewars|atcoder|topcoder|coding.?bat", re.I)
COMMON = re.compile(r"\b(?:a|an|the|of|to|is|that|for|in|from|by|on|with|if|and|"
                    r"return|returns|find|calculate|convert|determine|given|check|sort)\b", re.I)


def description(doc):
    """First English specification paragraph. Omit test snippets, URLs, and metadata."""
    lines = []
    for line in doc.splitlines():
        stripped = line.strip()
        if not stripped:
            if lines:
                break
            continue
        if STOP.search(stripped) or "http" in stripped or ">>>" in stripped:
            break
        lines.append(stripped)
    prose = re.split(r"(?:time|space) complexity\s*:", " ".join(lines), flags=re.I)[0].strip(' |"')
    if len(re.findall(r"[A-Za-z]+", prose)) < 5 or len(prose) > 400 or not COMMON.search(prose):
        return None
    if sum(c.isalpha() and c.isascii() for c in prose) < 0.9 * sum(c.isalpha() for c in prose):
        return None
    if re.search(r"\b(?:see also|see below|main program|doctest|https?|testing|test case|"
                 r"unittest|entry point|driver code)\b|(?:^|\s)def\s|\b\w+\s*=\s*[^=]", prose, re.I):
        return None
    return prose


def literal(node):
    """Accept only tiny JSON-preserving literal inputs/outputs from direct doctests."""
    if type(node) is ast.List:
        return bounded([literal(v) for v in node.elts])
    if type(node) is ast.Constant:
        value = node.value
    elif (type(node) is ast.UnaryOp and type(node.op) in (ast.USub, ast.UAdd)
          and type(node.operand) is ast.Constant and type(node.operand.value) in (int, float)):
        value = -node.operand.value if type(node.op) is ast.USub else node.operand.value
    else:
        raise ValueError("not a JSON literal")
    if value is not None and type(value) not in (str, bool, int, float):
        raise ValueError("not a JSON scalar")
    return bounded(value)


def extract_examples(doc, function_name):
    """Use only the doctest parser. Never call a runner or execute source."""
    cases = []
    try:
        examples = doctest.DocTestParser().get_examples(doc)
    except ValueError:
        return []
    for example in examples:
        if (example.exc_msg or not example.want.strip() or example.options
                or len(example.source) + len(example.want) > 1024):
            continue
        try:
            call = ast.parse(example.source.strip(), mode="eval").body
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                    or call.func.id != function_name or call.keywords):
                continue
            args = [literal(x) for x in call.args]
            answer = literal(ast.parse(example.want.strip(), mode="eval").body)
            case = dict(args=args, expected=answer)
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            continue
        if case not in cases:
            cases.append(case)
    return cases[:32]


class StripTypes(ast.NodeTransformer):
    def visit_AnnAssign(self, node):
        if node.value is None:
            return None
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)


def normalize(fn):
    """Drop docs and type hints, standardize the entry name, retain the actual algorithm."""
    fn = copy.deepcopy(fn)
    fn.name = "solve"
    fn.returns = None
    for arg in fn.args.args:
        arg.annotation = None
    fn.body = fn.body[1:]  # extraction requires a docstring
    return StripTypes().visit(fn)


def standalone(fn):
    if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)):
        return False
    locals_ = {a.arg for a in fn.args.args}
    locals_.update(n.id for n in ast.walk(fn) if type(n) is ast.Name and type(n.ctx) is ast.Store)
    for n in ast.walk(fn):
        if isinstance(n, FORBIDDEN) or (n is not fn and isinstance(n, ast.FunctionDef)):
            return False
        if isinstance(n, ast.Name) and n.id not in BUILTINS and n.id not in locals_:
            return False
        if isinstance(n, ast.Attribute) and n.attr not in METHODS:
            return False
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                if n.func.id not in BUILTINS or n.func.id in locals_:
                    return False
            elif not isinstance(n.func, ast.Attribute):
                return False
    return True


def extract(fn, path, excluded, seen):
    """A rejected item never contributes source, tests or prompts to the output."""
    args = fn.args
    if (fn.name.startswith(("_", "test", "main")) or fn.decorator_list
            or args.vararg or args.kwarg or args.posonlyargs or args.kwonlyargs
            or not 1 <= len(args.args) <= 5):
        return None, "signature"
    try:
        for default in args.defaults:
            if type(literal(default)) is list:
                return None, "mutable_default"
    except (ValueError, OverflowError, RecursionError):
        return None, "nonliteral_default"
    doc = ast.get_docstring(fn)
    prose = description(doc or "")
    if not prose:
        return None, "missing_or_weak_description"
    normalized = normalize(fn)
    if not standalone(normalized):
        return None, "unsupported_dependencies"
    source = ast.unparse(normalized)
    if len(LEXEME.findall(source)) > 188 or len(source) > 1000:
        return None, "long_solution"
    signature = source.splitlines()[0].removeprefix("def ").removesuffix(":")
    prompt = f"Implement the Python function {signature}.\n{prose}"
    prompt_id, body_id = prompt_hash(prompt), body_hash(normalized)
    held_text, held_code = excluded
    if prompt_id in held_text or prompt_hash(prose) in held_text or body_id in held_code:
        return None, "holdout_fingerprint"
    if prompt_id in seen[0] or body_id in seen[1]:
        return None, "duplicate"
    samples = extract_examples(doc, fn.name)
    status = "no_literal_examples"
    if samples:
        status = evaluate(source, samples)["status"]
        if status in ("wrong", "runtime", "syntax"):
            return None, "failing_examples"
    seen[0].add(prompt_id)
    seen[1].add(body_id)
    uid = digest(f"{VERSION}:{REVISION}:{path}:{fn.name}")[:16]
    return dict(id=uid, family="natural_" + path.split("/")[0], split="train",
                prompt=prompt, code=source, source=path, original_name=fn.name,
                entry_point="solve", check_status=status, literal_examples=len(samples),
                cases=samples if status == "pass" else []), "included"


def collect(files, excluded):
    counts, rows = Counter(), []
    seen = (set(), set())
    for name, path in sorted(files.items()):
        text = path.read_text(encoding="utf-8")
        if CONTEST.search(text):
            counts["file_contest_reference"] += 1
            continue
        if re.search(r"\b(?:copyright|licen[cs]e)\b", text, re.I):
            counts["file_license_excluded"] += 1
            continue
        try:
            tree = ast.parse(text, filename=name)
        except SyntaxError:
            counts["file_parser_rejected"] += 1
            continue
        for node in tree.body:
            if type(node) is ast.FunctionDef:
                row, reason = extract(node, name, excluded, seen)
                counts[reason] += 1
                if row:
                    rows.append(row)
    # Limit repetitive formula families; rank only by source-side evidence.
    kept = []
    used = Counter()
    for row in sorted(rows, key=lambda x: (x["check_status"] != "pass", -x["literal_examples"], x["id"])):
        if used[row["source"]] >= 4:
            counts["per_file_cap"] += 1
            counts["included"] -= 1
            continue
        used[row["source"]] += 1
        kept.append(row)
    counts.setdefault("holdout_fingerprint", 0)
    return sorted(kept, key=lambda x: x["id"]), counts


def report(rows, files, counts, holdouts):
    checked = [r for r in rows if r["check_status"] == "pass"]
    return dict(version=VERSION, training_only=True, source_repository="TheAlgorithms/Python",
                source_commit=REVISION, sources_sha256=SOURCES_DIGEST,
                license="MIT, see adjacent LICENSE.md", modules=len(files),
                files_used=len({r["source"] for r in rows}), train=len(rows), checked=len(checked),
                optional_unverified=len(rows) - len(checked),
                checked_cases=sum(len(r["cases"]) for r in checked),
                checked_two_or_more=sum(len(r["cases"]) >= 2 for r in checked),
                statuses=Counter(r["check_status"] for r in rows), filters=counts,
                families=Counter(r["family"] for r in rows), excluded_reference_rows=holdouts)


def write(cache, rows, info):
    if not rows:
        raise ValueError("No training examples")
    checked = [r for r in rows if r["check_status"] == "pass"]
    for name, split in (("train", rows), ("checked", checked)):
        raw = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in split).encode()
        info[name + "_sha256"] = hashlib.sha256(raw).hexdigest()
        (cache / (name + ".jsonl")).write_bytes(raw)
    (cache / "manifest.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use only the verified local cache")
    parser.add_argument("--preview", action="store_true", help="count downloaded sources without writing data")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    cache = args.cache
    if args.preview:
        materialize(cache, "LICENSE.md", LICENSE_GIT_SHA1, True)
        files = {path: materialize(cache, path, sha, True)
                 for path, sha in pinned(cache, True).items() if (cache / path).exists()}
    else:
        files = fetch(cache, args.offline)
    prompts, bodies, holdouts = excluded_hashes(cache, args.offline or args.preview)
    rows, counts = collect(files, (prompts, bodies))
    info = report(rows, files, counts, holdouts)
    if not args.preview:
        write(cache, rows, info)
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
