"""Produce a verification-gated train-only alpha arm. Does not fit a model."""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

from architecture.lex import LEXEME, Vocabulary
from benchmark.evaluate import read_jsonl
from .alpha_local import transform

CACHE = Path(__file__).with_name("cache")
SOURCE = CACHE / "broad-train.jsonl"
DEST = CACHE / "alpha"
SOURCE_SHA = "f580472780454e408d60132c74e59fedde169b70b160612cdc4d70314b849ca3"


def convert(rows):
    changed, ledger = [], []
    for row in rows:
        result, reason, slots = transform(row)
        if dict(result, code=row["code"]) != row:
            raise ValueError(f"{row['id']}: non-code field changed")
        if (result["code"] != row["code"]) != (reason == "changed"):
            raise ValueError("Inconsistent alpha change")
        changed.append(result)
        ledger.append(dict(id=row["id"], reason=reason, locals_renamed=slots))
    return changed, ledger


def vocab_only(original, alpha):
    """Same tokenizer fit corpus for both broad-only arms, not training examples."""
    return [dict(id="vocab/" + variant + "/" + r["id"], prompt=r["prompt"],
                 code=r["code"], split="train")
            for variant, rows in (("original", original), ("alpha", alpha)) for r in rows]


def size(rows, vocab):
    totals = Counter()
    locals_ = set()
    for row in rows:
        code = row["code"]
        fn = ast.parse(code).body[0]
        params = {a.arg for a in fn.args.args}
        locals_.update(n.id for n in ast.walk(fn) if isinstance(n, ast.Name)
                       and isinstance(n.ctx, ast.Store) and n.id not in params)
        totals["utf8"] += len(code.encode("utf-8"))
        totals["lexemes"] += len(LEXEME.findall(code))
        totals["target_tokens_including_eos"] += 1 + len(vocab.encode(code, vocab.bindings(row["prompt"])))
    totals["distinct_local_names"] = len(locals_)
    return totals


def report(rows, alpha, ledger, joint):
    texts = [row[k] for row in joint for k in ("prompt", "code")]
    vocab = Vocabulary.fit(texts, max_tokens=1024, symbols=8, arg_slots=4)
    before, after = size(rows, vocab), size(alpha, vocab)
    stats = dict(n=len(rows), source_sha256=SOURCE_SHA, reasons=Counter(x["reason"] for x in ledger),
                 bindings=sum(x["locals_renamed"] for x in ledger),
                 cases=sum(len(x["cases"]) for x in rows),
                 fit=dict(scope="broad-only union", max_tokens=1024, symbols=8, arg_slots=4,
                          vocabulary_size=len(vocab.tokens)),
                 original=before, alpha=after,
                 savings={k: before[k] - after[k] for k in before})
    stats["changed_by_source"] = Counter(row["id"].partition("/")[0]
                                         for row, item in zip(rows, ledger)
                                         if item["reason"] == "changed")
    stats["shorter_equal_longer_bytes"] = Counter(
        "shorter" if x < y else "longer" if x > y else "equal"
        for x, y in ((len(a["code"].encode()), len(b["code"].encode()))
                     for a, b in zip(alpha, rows)))
    return stats


def emit(name, rows):
    path = DEST / name
    raw = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows).encode()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return dict(n=len(rows), sha256=hashlib.sha256(raw).hexdigest())


def build():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected broad training split")
    rows = list(read_jsonl(SOURCE).values())
    alpha, ledger = convert(rows)
    joint = vocab_only(rows, alpha)
    stats = report(rows, alpha, ledger, joint)
    DEST.mkdir(exist_ok=True)
    stats["outputs"] = {name: emit(name + ".jsonl", group) for name, group in
                        (("train", alpha), ("vocab", joint), ("reasons", ledger))}
    (DEST / "manifest.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
