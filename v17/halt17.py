"""Fit an early-exit policy without exposing a depth or a target number of steps."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from fit17 import pack
from objects import Stopper, load
from samples import batches

COST = 0.025
LIMIT = 6


@torch.no_grad()
def collect(net, seed):
    xs = []
    costs = []
    mem = net.objects
    for i, rows in enumerate(batches(seed + 80122, 290, size=12)):
        if i % 5:
            continue
        x, y, lengths = pack(net.alpha, rows)
        state, _, _ = mem.ingest(net.emb, x, lengths=lengths)
        address = mem.address(state)
        inputs = []
        losses = []
        for t in range(1, LIMIT + 1):
            mem.tick(state)
            val = mem.read(state)
            inputs.append(Stopper.features(address, state.pending))
            loss = F.cross_entropy(mem.scores(net.emb, val), y[:, 0], reduction="none")
            losses.append(loss + COST * t)
        xs.append(torch.stack(inputs, dim=1))
        costs.append(torch.stack(losses, dim=1))
    return torch.cat(xs), torch.cat(costs)


def train(path):
    seed = torch.load(path, map_location="cpu", weights_only=True)["seed"]
    torch.manual_seed(seed)
    net = load(path)
    x, cost = collect(net, seed)
    model = Stopper()
    opt = torch.optim.AdamW(model.parameters(), lr=0.04, weight_decay=0.001)
    # At every prefix, is any later exit worth its extra cost? Supervise even
    # steps the current policy almost never reaches. No node count or path label.
    future = cost[:, 1:].flip(1).cummin(1).values.flip(1)
    target = (cost[:, :-1] <= future).float()
    for _ in range(400):
        obj = F.binary_cross_entropy_with_logits(model(x[:, :-1]), target)
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
    print(path, len(x), float(obj.detach()), flush=True)
    torch.save(model.state_dict(), path.with_suffix(".stop.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    for path in p.parse_args().paths:
        train(path)
