"""Short generated English docstring-to-Python TRAIN examples, not human questions."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re

from architecture.lex import LEXEME
from .evaluate import evaluate
from .mbpp import EXCLUDE_TOPICS, assertion, normalized, parse, prior_hashes, raw_hashes
from .mbpp_fetch import CACHE as MBPP_CACHE, FILES
from .natural import CONTEST, description
from .natural_exclude import body_hash, digest, prompt_hash
from .oci_source import CACHE, REV, SHARDS, candidates, notices, pinned_shard

VERSION = "oci-doc-v1"
TOPIC = re.compile(
    r"\b(?:numbers?|integers?|strings?|lists?|arrays?|text|words?|characters?|digits?|positive|"
    r"negative|even|odd|sum|average|mean|median|sides?|rectangle|square|circle|triangle|temperature|"
    r"celsius|palindrome|maximum|minimum|names?|letters?|substrings?|sentences?|scores?|angles?)\b", re.I)
EXCLUDE = re.compile(
    r"\b(?:security|passwords?|users?|login|token|keypair|passcode|secret|encrypt\w*|decrypt\w*|"
    r"attacks?|exploit\w*|credentials?|phish\w*|network|servers?|socket|urls?|urls|http\w*|web|"
    r"files?|paths?|commands?|shell|database|malware|virus|vulnerab\w*|armed|guns?|war|soldiers?|"
    r"weapons?|bullets?|bombs?|ammo|torpedoes?|arrows?|swords?|killing|victims?|missiles?|"
    r"drone\w*|medical|patients?|dosage|drugs?|humaneval|exercism|mbpp)\b", re.I)
FENCE = re.compile(r"\s*```python\s+(.*?)\s*```\s*", re.S)


def signatures(fn):
    """Strict literal-insensitive de-duplication, plus coarser skeleton for group splits."""
    node = copy.deepcopy(fn)
    if ast.get_docstring(node) is not None:
        node.body = node.body[1:]
    for item in ast.walk(node):
        if isinstance(item, ast.Constant):
            item.value = type(item.value).__name__
    shape = body_hash(node)
    operators = (ast.operator, ast.unaryop, ast.cmpop, ast.boolop)
    skeleton = ["OP" if isinstance(n, operators) else type(n).__name__
                for n in ast.walk(ast.Module(body=node.body, type_ignores=[]))]
    return shape, digest(" ".join(skeleton))


def control_flow(fn):
    kinds = {type(x) for x in ast.walk(fn)}
    branch = bool(kinds & {ast.If, ast.IfExp})
    if ast.For in kinds:
        return "loop_branch" if branch else "loop"
    if branch:
        return "branch"
    return "comprehension" if ast.ListComp in kinds else "straight"


def references():
    """Filter training only by one-way fingerprints of all earlier sources."""
    path = MBPP_CACHE / "source" / "mbpp.jsonl"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES["mbpp.jsonl"][1]:
        raise ValueError("Unexpected MBPP source")
    texts, programs, counts = prior_hashes(MBPP_CACHE, True)
    shapes = set()
    for line in raw.splitlines():
        task = json.loads(line)
        prompts, bodies = raw_hashes(task)
        texts.update(prompts)
        programs.update(bodies)
        try:
            for node in parse(task["code"]).body:
                if isinstance(node, ast.FunctionDef):
                    shapes.add(signatures(node)[0])
        except (ValueError, SyntaxError, RecursionError):
            pass
    counts["mbpp_all_raw"] = len(raw.splitlines())
    return (texts, programs, shapes), counts


def probes(name, tests, statuses):
    raw = json.loads(tests)
    if not isinstance(raw, list) or not 3 <= len(raw) <= 32:
        raise ValueError("unexpected test count")
    if json.loads(statuses) != ["pass"] * len(raw):
        raise ValueError("not all upstream checks passed")
    cases = [assertion(t, name) for t in raw]
    if len({json.dumps(x["args"]) for x in cases}) < 3:
        raise ValueError("not enough distinct primary inputs")
    return cases


def extract(row, blocked, seen):
    _, uid, question, answer, tests, statuses = row
    if not all(isinstance(s, str) for s in row[1:]):
        return None, "metadata"
    if not re.fullmatch(r"[a-z0-9]{32}", uid):
        return None, "id"
    if any(pattern.search(question + "\n" + answer) for pattern in (EXCLUDE_TOPICS, EXCLUDE, CONTEST)):
        return None, "scope"
    match = FENCE.fullmatch(answer)
    if not match or not match[1].startswith("def "):
        return None, "not_plain_function"
    try:
        tree = parse(match[1])
    except (ValueError, SyntaxError, RecursionError):
        return None, "parse"
    if len(tree.body) != 1 or type(tree.body[0]) is not ast.FunctionDef:
        return None, "extra_code"
    fn = tree.body[0]
    prose = description(ast.get_docstring(fn) or "")
    if not prose or len(prose) > 280 or not TOPIC.search(prose) or "```" in prose:
        return None, "spec"
    if (fn.name.startswith("_") or not 1 <= len(fn.args.args) <= 5
            or not any(isinstance(n, ast.Return) for n in ast.walk(fn))):
        return None, "not_utility"
    try:
        code = normalized(fn)
    except ValueError:
        return None, "entry"
    if len(LEXEME.findall(code)) > 160:
        return None, "long"
    try:
        cases = probes(fn.name, tests, statuses)
    except (ValueError, TypeError, RecursionError, OverflowError, SyntaxError):
        return None, "nonliteral_or_invalid_probes"
    verdict = evaluate(code, cases)
    if not verdict["passed"]:
        return None, "guard_" + verdict["status"]
    signature = code.splitlines()[0].removeprefix("def ").removesuffix(":")
    prompt = f"Implement the Python function {signature}.\n{prose}"
    original, spec = prompt_hash(question), prompt_hash(prose)
    texts = {original, spec, prompt_hash(prompt)}
    body = body_hash(fn)
    shape, group = signatures(fn)
    if not texts.isdisjoint(blocked[0]) or body in blocked[1] or shape in blocked[2]:
        return None, "previous_sources"
    if not texts.isdisjoint(seen[0]) or shape in seen[1] or uid in seen[2]:
        return None, "duplicate"
    seen[0].update(texts)
    seen[1].add(shape)
    seen[2].add(uid)
    kind = control_flow(fn)
    return dict(id=f"oci/{uid}", prompt=prompt, code=code, cases=cases, entry_point="solve",
                split="train", family="oci_" + kind, control_flow=kind,
                source_prompt_sha256=original, spec_sha256=spec,
                body_shape_sha256=shape, group_sha256=group), "included"


def write(path, tasks):
    raw = "".join(json.dumps(t, separators=(",", ":")) + "\n" for t in tasks).encode()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return dict(n=len(tasks), sha256=hashlib.sha256(raw).hexdigest(),
                cases=sum(len(t["cases"]) for t in tasks),
                groups=len({t["group_sha256"] for t in tasks}),
                kinds=Counter(t["control_flow"] for t in tasks))


def build(cache=CACHE, offline=False):
    if (cache / "READY").exists():
        raise FileExistsError("Frozen checked corpus: reproduce with --cache in a new directory")
    notices(cache, offline)
    blocked, previous = references()
    seen = (set(), set(), set())
    output, counts, files = [], Counter(), {}
    shards_used = []
    for number in range(len(SHARDS)):
        path = pinned_shard(cache, number, offline)
        initial_count = len(output)
        for row in candidates(path):
            result, status = extract(row, blocked, seen)
            counts[status] += 1
            if result:
                output.append(result)
                if len(output) in (256, 512, 1024):
                    name = f"checked-{len(output)}.jsonl"
                    files[name] = write(cache / name, output)
                    print(name, files[name], flush=True)
                if len(output) >= 2048:
                    break
        shards_used.append(dict(shard=number, added=len(output) - initial_count))
        print("shard", number, "cumulative", len(output), flush=True)
        if len(output) >= 2048:
            break
    files["checked.jsonl"] = write(cache / "checked.jsonl", output)
    info = dict(version=VERSION, source_revision=REV, shards=SHARDS,
                license="CC BY 4.0, see ATTRIBUTION.txt", previous_sources=previous,
                candidate_counts=counts, shard_contribution=shards_used, files=files)
    (cache / "manifest.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    report = build(args.cache, args.offline)
    print(report["candidate_counts"])
    print(report["files"]["checked.jsonl"])
