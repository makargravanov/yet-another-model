"""Freeze the trained writer. Learn when to stop from answer likelihood plus step cost."""

import argparse
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from session16 import Session
from workspace import Stopper, load, stop_path

# isort: split
from dataset import chains

COST = 0.025
LIMIT = 6


@torch.no_grad()
def collect(net, alpha, seed):
    rng = random.Random(seed + 45901)
    xs = []
    ys = []
    for i in range(48):
        hops = i % 3
        level = rng.randrange(hops + 1)
        rows = [row for group in chains(rng, 24, "train", hops, level) for row in group]
        ids = torch.tensor([alpha.encode(f + q) for f, q, _ in rows])
        target = torch.tensor([alpha.encode(a)[0] for _, _, a in rows])
        session = Session(net, alpha)
        session.ingest(ids)
        st = session.workspace
        gate = net.writer.route(st.hidden[0])[:, 3].sigmoid()
        x = []
        loss = []
        for n in range(1, LIMIT + 1):
            prior, prev = st.work, st.reader
            session.think()
            x.append(Stopper.features(st, prior, prev, gate))
            loss.append(F.nll_loss(session.probabilities(), target, reduction="none") + COST * n)
        xs.append(torch.stack(x, dim=1))
        ys.append(torch.stack(loss, dim=1))
    return torch.cat(xs), torch.cat(ys)


def fit(path):
    seed = int(path.stem.split("-")[-1])
    torch.manual_seed(seed)
    net, alpha = load(path)
    x, cost = collect(net, alpha, seed)
    stopper = Stopper()
    opt = torch.optim.AdamW(stopper.parameters(), lr=0.03, weight_decay=0.001)
    for _ in range(350):
        p = stopper(x[:, :-1]).sigmoid()
        alive = F.pad((1 - p).cumprod(dim=1), (1, 0), value=1.0)
        weight = alive * F.pad(p, (0, 1), value=1.0)
        objective = (weight * cost).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    print(path, float(objective.detach()), flush=True)
    torch.save(stopper.state_dict(), stop_path(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    for path in p.parse_args().paths:
        fit(path)
