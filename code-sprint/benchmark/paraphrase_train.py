"""Train-only pipeline prompt reframing. No test readers, models, or target-derived text."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

from architecture.lex import LEXEME

VERSION = "pipeline-framing-v1"
DEFAULT_INPUT = Path(__file__).with_name("data") / "train.jsonl"
DEFAULT_OUT = Path(__file__).with_name("cache") / "paraphrase"
STYLES = ("question", "bullets", "labels", "final_type")
DOMAINS = ("an integer", "a list of integers")
ENDINGS = {"Return the result.", "Return it.", "Return the total.",
           "Return the sum.", "Return the length.", "Count the remaining items."}


@dataclass(frozen=True)
class Request:
    domain: str
    steps: tuple[str, ...]
    output: str


def parse_train_prompt(prompt):
    """Split at known training separators, not at arbitrary punctuation."""
    head, sep, output = prompt.rpartition(". ")
    if not sep or output not in ENDINGS:
        raise ValueError("Not a pipeline training prompt")
    for domain in DOMAINS:
        for header, connector in ((f"Write solve(x) for {domain}: ", ", then "),
                                  (f"Implement solve(x) on {domain}. ", ". Then ")):
            if head.startswith(header):
                steps = tuple(head[len(header):].split(connector))
                if not 2 <= len(steps) <= 4 or not all(steps):
                    raise ValueError("Expected 2–4 nonempty ordered steps")
                return Request(domain, steps, output)
    raise ValueError("Unexpected pipeline training header")


def reframe(request, style):
    kind, result = request.domain, request.output
    steps = [s[0].lower() + s[1:] for s in request.steps]
    if style == "question":
        actions = "; ".join(steps)
        return f"Could you code solve(x) for {kind}?\nIn order, {actions}.\n{result}"
    if style == "bullets":
        bullets = "\n".join(f"- {s}" for s in steps)
        return f"Create solve(x) accepting {kind}.\nUse this sequence:\n{bullets}\n{result}"
    if style == "labels":
        actions = " -> ".join(steps)
        return f"Python routine: solve(x)\nArgument: {kind}\nProcedure: {actions}\n{result}"
    if style == "final_type":
        actions = ". Afterwards, ".join(steps)
        return f"Write solve(x) in Python. First, {actions}. {result} Expect x to be {kind}."
    raise ValueError(f"Unknown style: {style}")


def choose_styles(rows, seed):
    """Hold back approximately 40% of each family, independently of row order or content."""
    families = defaultdict(list)
    for row in rows:
        if row.get("split") != "train" or row.get("family") not in {"integer", "list"}:
            raise ValueError("Only pipeline training rows are allowed")
        families[row["family"]].append(row["id"])
    if not rows or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Empty split or repeated task id")

    def rank(uid):
        return hashlib.sha256(f"{VERSION}:{seed}:{uid}".encode()).digest()

    choices = {}
    for family, ids in families.items():
        keep = round(0.4 * len(ids))
        offset = 0 if family == "integer" else 1
        for i, uid in enumerate(sorted(ids, key=rank)):
            choices[uid] = "unchanged" if i < keep else STYLES[(i - keep + offset) % len(STYLES)]
    return choices


def check_row(old, new, style):
    if old != dict(new, prompt=old["prompt"]):
        raise ValueError("Non-prompt field changed")
    source, target = old["prompt"], new["prompt"]
    if (source == target) != (style == "unchanged"):
        raise ValueError("Unexpected untouched row or mutation")
    if re.findall(r"\d+", target) != re.findall(r"\d+", source):
        raise ValueError("Changed literal or literal order")
    request = parse_train_prompt(source)
    if request.domain not in target or target.count("solve(x)") != 1:
        raise ValueError("Changed domain or signature")
    # All clauses, including the output action, must survive in source order.
    remaining = target.casefold()
    for phrase in (*request.steps, request.output):
        _, match, remaining = remaining.partition(phrase.casefold())
        if not match:
            raise ValueError("Lost or reordered instruction")


def augment(rows, seed=814):
    choices = choose_styles(rows, seed)
    changed = []
    for row in rows:
        style = choices[row["id"]]
        text = row["prompt"]
        if style != "unchanged":
            text = reframe(parse_train_prompt(text), style)
        rewritten = dict(row, prompt=text)
        check_row(row, rewritten, style)
        changed.append(rewritten)
    if len(set(r["prompt"] for r in changed)) != len(changed):
        raise ValueError("Repeated prompt after reshaping")
    return changed, choices


def prompt_lengths(rows):
    sizes = [len(LEXEME.findall(r["prompt"])) for r in rows]
    return dict(mean=round(mean(sizes), 2), max=max(sizes))


def target_digest(rows):
    objects = [{k: v for k, v in row.items() if k != "prompt"} for row in rows]
    return hashlib.sha256(json.dumps(objects, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def generate(src, out, seed):
    if src.resolve() == (out / "train.jsonl").resolve():
        raise ValueError("Keep the original split distinct")
    raw = src.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    rewritten, choices = augment(rows, seed)
    output = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rewritten).encode()
    report = dict(version=VERSION, seed=seed, n=len(rows), split="train",
                  counts=Counter(choices.values()),
                  by_family={f: Counter(choices[r["id"]] for r in rows if r["family"] == f)
                             for f in ("integer", "list")},
                  before_lexemes=prompt_lengths(rows), after_lexemes=prompt_lengths(rewritten),
                  input_sha256=hashlib.sha256(raw).hexdigest(),
                  output_sha256=hashlib.sha256(output).hexdigest(),
                  non_prompt_fields_sha256=target_digest(rows))
    if report["non_prompt_fields_sha256"] != target_digest(rewritten):
        raise ValueError("Changed training targets")
    out.mkdir(exist_ok=True, parents=True)
    (out / "train.jsonl").write_bytes(output)
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=814)
    args = parser.parse_args()
    print(json.dumps(generate(args.input, args.out, args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
