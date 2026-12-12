"""Paired experiments with the same frozen backbone and final answer supervision."""

import argparse
import json
import math
import random
import time

import torch
from torch.nn import functional as F

from workspace import ROOT, start

# isort: split
from contextlib import chdir

from corpus import books
from dataset import chains
from memory import OLD
from mixed import examples
from spacing import render

STEPS = 850


def batches(seed, steps):
    rng = random.Random(199733 + seed)
    for i in range(steps):
        # The curriculum starts with direct queries and introduces longer programs.
        maximum = 0 if i < 110 else (1 if i < 270 else 2)
        depth = rng.randrange(maximum + 1)
        ask = depth if rng.random() < 0.7 else rng.randrange(depth + 1)
        groups = chains(rng, 12, "train", depth, ask)
        if rng.random() < 0.35:
            sep = " " * rng.randrange(3) + "=" + " " * rng.randrange(3)
            groups = [render(g, [sep] * (2 * (depth + 1))) for g in groups]
        yield depth, [row for group in groups for row in group]


def replay(alpha, seed):
    rng = random.Random(70881 + seed)
    with chdir(OLD):
        corpus = "\n".join(books("train").values())
    while True:
        texts = []
        for _ in range(4):
            pos = rng.randrange(len(corpus) - 80)
            texts.append(corpus[pos : pos + 80])
        for kind in ("write", "story"):
            texts.extend("".join(row) for g in examples(rng, kind, 4) for row in g)
        ids = [alpha.encode(s) for s in texts]
        yield torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in ids], batch_first=True)


def train(seed, commit, steps=STEPS):
    torch.manual_seed(seed)
    model, alpha = start(seed, commit)
    name = ("write" if commit else "read") + f"-{seed}"
    n = sum(p.numel() for p in model.writer.parameters())
    meta = {
        "seed": seed,
        "commit": commit,
        "params": n,
        "steps": steps,
        "base": f"adaptive-{seed}.pt",
        "history": [],
    }
    print(name, meta, flush=True)
    opt = torch.optim.AdamW(model.writer.parameters(), lr=0.007, weight_decay=0.001)
    preserve = replay(alpha, seed)
    stats = {}
    since = time.process_time()
    for i, (depth, rows) in enumerate(batches(seed, steps)):
        ids = torch.tensor([alpha.encode(f + q) for f, q, _ in rows])
        gold = torch.tensor([alpha.encode(a) for _, _, a in rows])
        opt.param_groups[0]["lr"] = 0.007 * (0.6 + 0.4 * math.cos(i / steps * math.pi))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            # The frozen LM is causal, so its first output never sees the gold digit.
            base = model.base(torch.cat((ids, gold[:, :1]), dim=1))[:, -2:]
        state = model.writer.ingest(model.emb, ids)
        model.run(state, 4)
        pred = model.writer.log_probs(model.emb, state, base[:, 0])
        raw = model.writer.scores(model.emb, state)
        loss = F.nll_loss(pred, gold[:, 0]) + 0.7 * F.cross_entropy(raw, gold[:, 0])
        state = model.writer.ingest(model.emb, gold[:, :1], state)
        model.run(state, 4)
        loss = loss + F.nll_loss(model.writer.log_probs(model.emb, state, base[:, 1]), gold[:, 1])
        # Preserve the base distribution on replayed contexts. No hint about addresses or hops.
        other = next(preserve)
        features, _ = model.writer.input(model.emb[other])
        gate = model.writer.route(features)[..., 3]
        loss = loss + 0.35 * F.softplus(gate[other != 0]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.writer.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        stats.setdefault(depth, []).append(float((raw.argmax(-1) == gold[:, 0]).float().mean()))
        if (i + 1) % 50 == 0:
            row = {
                "step": i + 1,
                "cpu": round(time.process_time() - since, 2),
                "accuracy": {k: round(sum(j) / len(j), 4) for k, j in stats.items()},
            }
            print(name, row, flush=True)
            meta["history"].append(row)
            stats.clear()
    torch.save({**meta, "writer": model.writer.state_dict()}, ROOT / (name + ".pt"))
    (ROOT / (name + ".json")).write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--mode", choices=["both", "write", "read"], default="both")
    args = p.parse_args()
    torch.set_num_threads(1)
    for commit in [True, False] if args.mode == "both" else [args.mode == "write"]:
        train(args.seed, commit)
