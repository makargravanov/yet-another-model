"""Follow-up to mitigate forgetting. Retrain both versions on the same broad mixture."""

import argparse
import math
import random
import time
from contextlib import chdir

import torch
from torch.nn import functional as F

from memory import OLD, ROOT, load

# isort: split
from corpus import Sampler, books
from learn import batch_loss, save
from mixed import examples, labeled
from spacing import render

from benchmark import checkpoint


def separators(fmt):
    return [" " * fmt.randrange(3) + "=" + " " * fmt.randrange(3) for _ in range(2)]


def train(seed, version, steps=600):
    source = checkpoint(version, "mixed", seed)
    net, alpha = load(source)
    net.train()
    rng = random.Random(13790 + seed)
    fmt = random.Random(24891 + seed)
    with chdir(OLD):
        sampler = Sampler(alpha, list(books("train").values()), 10005 + seed)
    meta = {
        "seed": seed,
        "kind": "delta" if version == "v14" else "graph",
        "base": str(source.relative_to(ROOT.parent)),
        "steps": steps,
        "history": [],
    }
    opt = torch.optim.AdamW(net.parameters(), lr=0.00045, betas=(0.9, 0.98), foreach=True)
    since = time.process_time()
    losses = {}
    for step in range(1, steps + 1):
        task = ("code", "story", "literature", "code", "write", "literature")[(step - 1) % 6]
        opt.param_groups[0]["lr"] = 0.00045 * (0.6 + 0.4 * math.cos(math.pi * step / steps))
        opt.zero_grad(set_to_none=True)
        if task == "literature":
            loss = batch_loss(net, sampler.sample(12, 96))
        else:
            groups = examples(rng, task, 16 if task == "write" else 12)
            if task == "code":
                groups = [render(group, separators(fmt)) for group in groups]
            x, y = labeled(alpha, groups)
            loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.setdefault(task, []).append(loss.item())
        if step % 150 == 0:
            row = {
                "step": step,
                "cpu": round(time.process_time() - since, 2),
                "loss": {k: round(sum(j) / len(j), 5) for k, j in losses.items()},
            }
            meta["history"].append(row)
            print(version, seed, row, flush=True)
            losses.clear()
    save(str(ROOT / f"{version}-balanced-{seed}"), net, alpha, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    for version in ("v14", "v13"):
        train(args.seed, version)
