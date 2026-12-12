"""Paired follow-up after the spacing failure. Split on canonical facts before formatting."""

import random
from pathlib import Path

import torch
from torch.nn import functional as F

from learn import load, save
from mixed import examples, labeled
from tasks import measure, test_groups


def render(group, separators):
    facts = group[0][0]
    lines = facts.splitlines(keepends=True)
    text = "".join(line.replace(" = ", sep) for line, sep in zip(lines, separators, strict=True))
    return [(text, question, answer) for _, question, answer in group]


def check(net, alpha):
    pairs = test_groups()["code_2"]
    formats = {
        "standard": (" = ", " = "),
        "compact": ("=", "="),
        "different_lines": ("=", " = "),
        "one_sided": ("= ", " ="),
        "double": ("  =  ", "  =  "),
    }
    return {
        key: measure(net, alpha, [render(group, seps) for group in pairs])
        for key, seps in formats.items()
    }


def run(seed, vary, steps=200):
    source = f"mixed-graph-{seed}.pt"
    net, alpha = load(source)
    net.train()
    rng = random.Random(4809 + seed)
    fmt = random.Random(6904 + seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0004, betas=(0.9, 0.98), foreach=True)
    for _ in range(steps):
        groups = examples(rng, "code", 12)
        if vary:
            groups = [render(group, fmt.choices((" = ", "="), k=2)) for group in groups]
        x, y = labeled(alpha, groups)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    net.eval()
    key = f"{'varied' if vary else 'fixed'}-{seed}"
    stats = check(net, alpha)
    print(key, {k: s["correct"] for k, s in stats.items()}, flush=True)
    save(
        "spacing/" + key,
        net,
        alpha,
        {"kind": "graph", "seed": seed, "base": source, "steps": steps, "varied": vary, "test": stats},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    Path("spacing").mkdir(exist_ok=True)
    for seed in (17, 83):
        for vary in (False, True):
            run(seed, vary)
