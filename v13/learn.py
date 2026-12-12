import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from corpus import Alphabet, Sampler, books
from networks import build


def batch_loss(model, data):
    logits = model(data[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), data[:, 1:].flatten())


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    alphabet = Alphabet(checkpoint["alphabet"])
    net = build(checkpoint["kind"], alphabet.size)
    net.load_state_dict(checkpoint["weights"])
    return net.eval(), alphabet


def save(name, model, alpha, meta):
    Path(name + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    torch.save(dict(weights=model.state_dict(), alphabet=alpha.chars, **meta), name + ".pt")


def train(args):
    torch.manual_seed(args.seed)
    train_data = list(books("train").values())
    alphabet = Alphabet.from_train(train_data)
    model = build(args.kind, alphabet.size)
    sampler = Sampler(alphabet, train_data, args.seed)
    dev = Sampler(alphabet, books("dev").values(), 123).sample(128, args.length).split(16)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), foreach=True)
    meta = dict(
        **vars(args),
        params=sum(p.numel() for p in model.parameters()),
        vocab=alphabet.size,
        torch=str(torch.__version__),
        history=[],
    )
    print(meta, flush=True)
    losses = []
    cpu = 0.0
    start = time.process_time()
    for step in range(1, args.steps + 1):
        data = sampler.sample(args.batch, args.length)
        opt.param_groups[0]["lr"] = (
            args.lr * min(step / 80, 1.0) * (0.55 + 0.45 * math.cos(math.pi * step / args.steps))
        )
        opt.zero_grad(set_to_none=True)
        loss = batch_loss(model, data)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        if step in (10, 50, 100, args.steps) or step % 250 == 0:
            cpu += time.process_time() - start
            model.eval()
            with torch.no_grad():
                val = sum(batch_loss(model, x).item() for x in dev) / len(dev)
            rec = {
                "step": step,
                "cpu": round(cpu, 2),
                "train_bpc": round(sum(losses) / len(losses) / math.log(2), 5),
                "dev_bpc": round(val / math.log(2), 5),
            }
            print(rec, flush=True)
            meta["history"].append(rec)
            losses.clear()
            model.train()
            start = time.process_time()
    save(f"{args.kind}-{args.seed}", model, alphabet, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("graph", "transformer", "gru"))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--lr", type=float, default=0.0025)
    torch.set_num_threads(1)
    train(p.parse_args())
