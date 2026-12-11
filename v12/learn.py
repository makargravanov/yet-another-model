"""Train by marginal probability of the final text only."""

import argparse
import json
import random
from pathlib import Path

import torch

from dataset import Sample, dev, draw
from temporal import init


def loss(model, codec, rows, steps=6, economy=False):
    state = model.store([r.source for r in rows])
    mass = model.router.start(state, [r.question for r in rows])
    # Sum over all possible stopping times and ending nodes, without gold paths.
    endpoints = torch.zeros_like(mass)
    for i in range(steps):
        endpoints = endpoints + mass * state.stops * (0.9**i if economy else 1.0)
        if i + 1 < steps:
            mass = model.router.advance(mass * (1 - state.stops), state.edges, state.targets)
    b, n, d = state.values.shape
    digit = torch.tensor([codec.encode(r.answer)[0] for r in rows])
    prefix = torch.stack((torch.ones_like(digit), digit), 1).repeat_interleave(n, 0)
    targets = torch.stack((digit, torch.full_like(digit, 2)), 1).repeat_interleave(n, 0)
    scores = model.decode(
        state.values.reshape(b * n, 1, d), torch.zeros(b * n, 1, dtype=torch.bool), prefix
    )
    logp = scores.log_softmax(-1).gather(2, targets.unsqueeze(-1)).sum(1).reshape(b, n)
    # Probability of unresolved reads is left out of the answer mass.
    objective = -torch.logsumexp(logp + endpoints.clamp_min(1e-30).log(), dim=1).mean()
    if economy:
        objective = objective + 0.01 * state.gates.sum() / state.stops.numel()
    return objective


@torch.no_grad()
def validate(model, codec, rows):
    state = model.store([r.source for r in rows])
    ids, reads, halted = model.ask(state, [r.question for r in rows])
    return {
        "correct": sum(
            seq[:2] == [codec.encode(row.answer)[0], codec.END] for seq, row in zip(ids.tolist(), rows)
        ),
        "halted": int(halted.sum()),
        "mean_reads": round(float(reads.float().mean()), 2),
    }


def vary(row, rng):
    # Training augmentation only. Preserve assignment meaning and vary surface form.
    lines = []
    for line in row.source.splitlines():
        lhs, rhs = line.split(" = ")
        k = rng.choice((0, 0, 1, 2))
        lines.append(lhs + " = " + "(" * k + rhs + ")" * k)
    return Sample("\n".join(lines), row.question, row.answer)


def train(args):
    model, codec = init(args.seed, args.single)
    rng = random.Random(args.seed)
    style = random.Random(args.seed + 210)
    opt = torch.optim.AdamW(model.router.parameters(), lr=0.006)
    valid = dev()
    log = {
        "config": vars(args),
        "params": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.router.parameters()),
        "history": [],
    }
    print(log, flush=True)
    for step in range(1, args.steps + 1):
        rows = [rng.choice(draw(rng)) for _ in range(32)]
        if args.vary:
            rows = [vary(row, style) for row in rows]
        opt.zero_grad(set_to_none=True)
        objective = loss(model, codec, rows, economy=args.economy)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.router.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step in (1, 25, 50, args.steps) or step % 100 == 0:
            entry = {
                "step": step,
                "loss": round(objective.item(), 6),
                "dev": validate(model, codec, valid),
            }
            print(entry, flush=True)
            log["history"].append(entry)
    name = (
        "varied" if args.vary else "single" if args.single else "compact" if args.economy else "temporal"
    ) + f"-{args.seed}"
    Path(name + ".json").write_text(json.dumps(log, indent=2) + "\n")
    torch.save(dict(model=model.state_dict(), pieces=codec.pieces, **log), name + ".pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--economy", action="store_true")
    mode.add_argument("--single", action="store_true")
    p.add_argument("--vary", action="store_true", help="with --single, vary RHS parentheses")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, choices=(17, 83), default=17)
    torch.set_num_threads(1)
    args = p.parse_args()
    if args.vary and not args.single:
        p.error("--vary requires --single")
    train(args)
