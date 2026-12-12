"""Evaluate consecutive non-overlapping 96-target blocks, starting each with a fresh state."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from corpus import books
from generate import Session
from learn import load
from networks import GraphLM

PROMPTS = ["В этот вечер он долго сидел у окна и думал о том, что ", "— Что же вы, — сказал он, — "]


def blocks(tokens, length=96):
    full = (len(tokens) - 1) // length
    if full:
        yield from tokens.unfold(0, length + 1, length).split(24)
    tail = tokens[full * length :]
    if len(tail) > 1:
        yield tail[None]


def summarize(loss, hits, n):
    return {"symbols": n, "bpc": round(loss / n / math.log(2), 6), "accuracy": round(hits / n, 6)}


@torch.inference_mode()
def score(model, alpha, texts, **options):
    stats = {}
    total = right = size = 0
    for name, text in texts.items():
        ids = torch.tensor(alpha.encode(text))
        loss = hits = n = 0
        for seq in blocks(ids):
            gold = seq[:, 1:].flatten()
            pred = model(seq[:, :-1], **options).flatten(0, 1)
            loss += F.cross_entropy(pred, gold, reduction="sum").item()
            hits += int(pred.argmax(-1).eq(gold).sum())
            n += gold.numel()
        assert n == len(ids) - 1
        stats[name] = dict(**summarize(loss, hits, n), unknown=int(ids.eq(0).sum()))
        total += loss
        right += hits
        size += n
    stats["all"] = summarize(total, right, size)
    return stats


def evaluate(path):
    model, alpha = load(path)
    texts = books("test")
    out = {"test": score(model, alpha, texts)}
    if isinstance(model, GraphLM):
        out["cut_edges"] = score(model, alpha, texts, links=False)
    out["samples"] = [
        {"prompt": prompt, "continuation": sample(model, alpha, prompt)} for prompt in PROMPTS
    ]
    print(path, out["test"]["all"], out.get("cut_edges", {}).get("all"), flush=True)
    path.with_suffix(".eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


def sample(model, alpha, prompt):
    session = Session(model, alpha)
    session.feed(prompt)
    return session.generate(250, 0.8, 17, 16)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    for path in p.parse_args().paths:
        evaluate(path)
