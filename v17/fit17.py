"""Fit the same event-memory architecture with and without auxiliary span labels."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from objects import ROOT, Model
from samples import batches

# isort: split
from train16 import replay


def pack(alpha, rows):
    x = [torch.tensor(alpha.encode(r.text)) for r in rows]
    y = torch.tensor([alpha.encode(r.answer) for r in rows])
    lengths = torch.tensor(list(map(len, x)))
    # Right padding is masked out of all gates, including the query latch.
    return torch.nn.utils.rnn.pad_sequence(x, batch_first=True), y, lengths


def fit(seed, mode, steps, dest):
    torch.manual_seed(seed)
    net = Model(seed)
    mem = net.objects
    n = sum(p.numel() for p in mem.parameters())
    stats = {"seed": seed, "params": n, "mode": mode, "steps": steps, "history": []}
    print(stats, flush=True)
    opt = torch.optim.AdamW(mem.parameters(), lr=0.009, weight_decay=0.001)
    preserve = replay(net.alpha, seed)
    history = []
    since = time.process_time()
    for i, rows in enumerate(batches(seed, steps, rich=mode != "short")):
        x, y, lengths = pack(net.alpha, rows)
        t = torch.arange(x.size(1))[None, :]
        mask = t < lengths[:, None]
        # Feed the target digit only to the route predicting character two.
        text = F.pad(x, (0, 1))
        idx = torch.arange(len(rows))
        text[idx, lengths] = y[:, 0]
        opt.param_groups[0]["lr"] = 0.009 * (0.65 + 0.35 * math.cos(math.pi * i / steps))
        opt.zero_grad(set_to_none=True)
        s, route, flags = mem.ingest(net.emb, text, compact=False, lengths=lengths)
        for _ in range(4):
            mem.tick(s)
        val = mem.read(s)
        if (mode in ("guided", "short") and i < 250) or (mode == "warm" and i < 125):
            val = val.detach()
        scores = mem.scores(net.emb, val)
        first = route[idx, lengths - 1]
        second = route[idx, lengths]
        # A uniform background for the frozen pathway during training. No v15 target hints.
        background = torch.zeros_like(scores)
        p = mem.output(net.emb, val, first, background)
        tail = mem.output(net.emb, val, second, background)
        loss = (
            F.nll_loss(p, y[:, 0]) + 0.7 * F.cross_entropy(scores, y[:, 0]) + F.nll_loss(tail, y[:, 1])
        )
        if mode in ("guided", "short") or (mode == "warm" and i < 125):
            labels = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(r.labels) for r in rows], batch_first=True
            ).float()
            loss = loss + 12 * F.binary_cross_entropy_with_logits(
                flags[:, :-1][mask], labels[mask], pos_weight=torch.tensor([1.0, 4.0, 4.0, 6.0])
            )
        other = next(preserve)
        _, gates, routes = mem.encode(net.emb, other)
        loss = (
            loss
            + 0.35 * (-routes.log_softmax(-1)[..., 0][other != 0]).mean()
            + 0.1 * F.softplus(gates[..., 2][other != 0]).mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            h = (p.argmax(-1) == y[:, 0]).float().mean().item()
            count = ((flags[:, :-1, 2] > 0) & mask).sum() / len(rows)
            history.append((h, count.item(), float(loss.detach())))
        if (i + 1) % 50 == 0 or i + 1 == steps:
            acc, slots, objective = torch.tensor(history).mean(0).tolist()
            entry = {
                "step": i + 1,
                "train_digit": round(acc, 4),
                "allocated": round(slots, 3),
                "loss": round(objective, 4),
                "cpu": round(time.process_time() - since, 2),
            }
            print(mode, seed, entry, flush=True)
            history.clear()
            stats["history"].append(entry)
            torch.save({**stats, "objects": mem.state_dict()}, dest / f"{mode}-{seed}.pt")
            (dest / f"{mode}-{seed}.json").write_text(json.dumps(stats, indent=2) + "\n")
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--mode", choices=["guided", "answer", "short", "warm"], default="guided")
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.dest.mkdir(exist_ok=True, parents=True)
    fit(args.seed, args.mode, args.steps, args.dest)
