import argparse
import math
import random
import time
from contextlib import chdir

import torch
from torch.nn import functional as F

from adaptive import ROOT, initialize

# isort: split
from balanced import separators
from corpus import Sampler, books
from learn import save
from memory import OLD, State
from mixed import examples, labeled
from spacing import render

from dataset import chains

SCHEDULE = ("chain", "code", "write", "chain", "story", "literature")


def batches(alpha, seed, steps):
    rng = random.Random(53221 + seed)
    fmt = random.Random(98765 + seed)
    with chdir(OLD):
        sampler = Sampler(alpha, list(books("train").values()), 13901 + seed)
    for i in range(steps):
        task = SCHEDULE[i % len(SCHEDULE)]
        if task == "literature":
            seq = sampler.sample(12, 96)
            x, y = seq[:, :-1], seq[:, 1:]
        else:
            if task == "chain":
                g = chains(rng, 12, "train")
            else:
                g = examples(rng, task, 16 if task == "write" else 12)
            if task == "code":
                g = [render(group, separators(fmt)) for group in g]
            x, y = labeled(alpha, g)
        yield task, x, y


def train(seed, variant, steps=1200):
    policy = "fixed" if variant == "fixed" else "adaptive"
    price = 0.002 if variant == "adaptive" else 0.0
    torch.manual_seed(seed)
    model, alpha = initialize(seed, policy)
    base, controller = [], []
    for name, p in model.named_parameters():
        (controller if name in ("bias", "halt.weight") else base).append(p)
    groups = [{"params": base, "peak": 0.00036}]
    if controller:
        groups.append({"params": controller, "peak": 0.003})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), foreach=True)
    log = {
        "policy": policy,
        "seed": seed,
        "steps": steps,
        "base": f"v14-balanced-{seed}.pt",
        "price": price if controller else 0,
        "params": sum(p.numel() for p in model.parameters()),
        "history": [],
    }
    print(log, flush=True)
    t = time.process_time()
    stats = {}
    for step, (task, x, y) in enumerate(batches(alpha, seed, steps), 1):
        for group in opt.param_groups:
            group["lr"] = group["peak"] * (0.6 + 0.4 * math.cos(math.pi * step / steps))
        opt.zero_grad(set_to_none=True)
        trace = {}
        pred = model.scan(x, State(), trace=trace)
        ce = F.cross_entropy(pred.flatten(0, 1), y.flatten())
        valid = x.ne(0)
        loss = ce + price * trace["expected"][valid].mean() if controller else ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        stats.setdefault(task, []).append([ce.item(), trace["depth"][valid].float().mean().item()])
        if step % 150 == 0 or step == steps:
            row = {
                "step": step,
                "cpu": round(time.process_time() - t, 2),
                "ce_reads": {
                    task: [round(sum(v) / len(v), 5) for v in zip(*vals)] for task, vals in stats.items()
                },
            }
            log["history"].append(row)
            stats.clear()
            print(row, flush=True)
    save(str(ROOT / f"{variant}-{seed}"), model, alpha, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--policy", choices=("fixed", "adaptive", "free", "all"), default="all")
    args = p.parse_args()
    torch.set_num_threads(1)
    for variant in ("adaptive", "fixed", "free") if args.policy == "all" else (args.policy,):
        train(args.seed, variant)
