"""Identical examples, schedule and optimizer to v13 mixed.py and spacing.py."""

import argparse
import math
import random
import time
from contextlib import chdir

import torch
from torch.nn import functional as F

from memory import OLD, ROOT, DeltaLM, load

# isort: split
from corpus import Sampler, books
from learn import batch_loss, save
from mixed import examples, labeled
from spacing import render


def train(seed, stage, steps):
    torch.manual_seed(seed)
    if stage == "mixed":
        net, alpha = DeltaLM.from_prose(seed)
        base = f"v13/graph-{seed}.pt"
        rng = random.Random(995 + seed)
        with chdir(OLD):
            sampler = Sampler(alpha, list(books("train").values()), 3455 + seed)
    else:
        base = f"mixed-{seed}.pt"
        net, alpha = load(ROOT / base)
        rng = random.Random(4809 + seed)
        fmt = random.Random(6904 + seed)
    net.train()
    params = sum(p.numel() for p in net.parameters())
    stats = {
        "kind": "delta",
        "params": params,
        "seed": seed,
        "base": base,
        "steps": steps,
        "stage": stage,
        "history": [],
    }
    print(stats, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0004, betas=(0.9, 0.98), foreach=True)
    start = time.process_time()
    losslog = {}
    for step in range(1, steps + 1):
        task = "code"
        if stage == "mixed":
            task = ("story", "literature", "code", "literature", "write", "literature")[(step - 1) % 6]
            opt.param_groups[0]["lr"] = 0.0009 * (0.6 + 0.4 * math.cos(math.pi * step / steps))
        opt.zero_grad(set_to_none=True)
        if task == "literature":
            loss = batch_loss(net, sampler.sample(12, 96))
        else:
            groups = examples(rng, task, 16 if task == "write" else 12)
            if stage == "varied":
                groups = [render(group, fmt.choices((" = ", "="), k=2)) for group in groups]
            x, y = labeled(alpha, groups)
            loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losslog.setdefault(task, []).append(loss.item())
        if step % 150 == 0 or step == steps:
            entry = {
                "step": step,
                "cpu": round(time.process_time() - start, 2),
                "loss": {k: round(sum(j) / len(j), 5) for k, j in losslog.items()},
            }
            stats["history"].append(entry)
            print(seed, stage, entry, flush=True)
            losslog.clear()
    save(str(ROOT / f"{stage}-{seed}"), net, alpha, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--stage", choices=["mixed", "fixed", "varied", "all"], default="all")
    args = p.parse_args()
    torch.set_num_threads(1)
    for stage in ["mixed", "fixed", "varied"] if args.stage == "all" else [args.stage]:
        train(args.seed, stage, 1500 if stage == "mixed" else 200)
