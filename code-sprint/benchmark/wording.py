"""Matched validation-only wording controls for the pipeline suite.

Regenerate English from known canonical operations. The models are given just
the prompt. This script does not read predictions or any test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from architecture.lex import LEXEME, Vocabulary
from .audit import decode, require
from .evaluate import evaluate, read_jsonl
from .generate import DEFAULT_DIR, FINISH, OPS

DEFAULT_OUT = Path(__file__).with_name("wording-data") / "cache"
VARIANTS = ("original", "familiar", "order", "connectors", "aliases")


def controls(row, seed):
    """Use only the two training phrasings for each operation and the final return."""
    rng = random.Random(f"wording-v1:{seed}:{row['id']}")
    steps, finish = decode(row)
    variants = [rng.randrange(2) for _ in steps]
    domain = "an integer" if row["family"] == "integer" else "a list of integers"
    header = f"Implement solve(x) on {domain}."
    tail = FINISH[finish].descriptions[rng.randrange(2)]

    def procedure(alias=False, separator=". Then "):
        clauses = [OPS[row["family"]][op].descriptions[i ^ alias].format(number)
                   for (op, number), i in zip(steps, variants)]
        clauses[0] = clauses[0].capitalize()
        return separator.join(clauses) + ". " + tail

    steps_text = procedure()
    return dict(original=row["prompt"],
                familiar=header + " " + steps_text,
                order=steps_text + " " + header,
                connectors=header + " " + procedure(separator=", then "),
                aliases=header + " " + procedure(alias=True))


def derive(train, val, seed):
    require(all(r["split"] == "train" for r in train.values()), "expected train split")
    require(all(r["split"] == "val" for r in val.values()), "expected validation split")
    require(not train.keys() & val.keys(), "train/validation overlap")
    training_prompts = {r["prompt"] for r in train.values()}
    known = {w for p in training_prompts for w in LEXEME.findall(p)}
    vocab = Vocabulary.fit([r[k] for r in train.values() for k in ("prompt", "code")])
    data = {v: [] for v in VARIANTS}
    for row in val.values():
        if row["challenge"] != "wording":
            continue
        require(evaluate(row["code"], row["cases"])["passed"], "bad reference")
        prompts = controls(row, seed)
        require(len(set(prompts.values())) == len(VARIANTS), "duplicate wording")
        require(not training_prompts.intersection(prompts.values()), "repeated training prompt")
        normal = vocab.encode(prompts["familiar"])
        require(Counter(normal) == Counter(vocab.encode(prompts["order"])), "order token multiset")
        require(len(normal) == len(vocab.encode(prompts["connectors"])), "connector length")
        for variant, prompt in prompts.items():
            if variant != "original":
                words = set(LEXEME.findall(prompt))
                require(words <= known and words <= vocab.ids.keys(), "new vocabulary in control")
            data[variant].append(dict(row, prompt=prompt, wording_variant=variant))
    require(data["original"], "validation split has no wording tasks")
    return data, vocab


def describe(rows, vocab):
    lengths, oov, fallbacks, lexical = [], Counter(), [], []
    for row in rows:
        prompt = row["prompt"]
        lengths.append(len(vocab.encode(prompt)))
        tokens = LEXEME.findall(prompt)
        lexical.append(len(tokens))
        unknown = [word for word in tokens if word not in vocab.ids]
        oov.update(unknown)
        fallbacks.append(sum(len(word.encode()) for word in unknown))
    return dict(n=len(rows), lexical_mean=round(mean(lexical), 2), encoded_mean=round(mean(lengths), 2),
                encoded_max=max(lengths), rows_with_byte_fallback=sum(n > 0 for n in fallbacks),
                fallback_bytes_mean=round(mean(fallbacks), 2), unknown_distinct=len(oov),
                unknown_occurrences=sum(oov.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DIR,
                        help="Directory containing pipeline train.jsonl and val.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=415)
    args = parser.parse_args()
    train_path, val_path = (args.data / name for name in ("train.jsonl", "val.jsonl"))
    data, vocab = derive(read_jsonl(train_path), read_jsonl(val_path), args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    metadata = dict(version="wording-v1", seed=args.seed, variants={},
                    vocabulary="pipeline train prompts + code only; default lexical tokenizer; no symbol slots",
                    sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (train_path, val_path)})
    for variant, rows in data.items():
        content = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
        (args.out / (variant + ".jsonl")).write_bytes(content)
        metadata["variants"][variant] = dict(describe(rows, vocab), sha256=hashlib.sha256(content).hexdigest())
    report = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    (args.out / "manifest.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
