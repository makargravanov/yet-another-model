import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from corpus import MODES, Codec, evaluation, train_example
from model import make_model


def batch(codec, rows):
    def pad(seqs):
        n = max(map(len, seqs))
        return torch.tensor([x + [codec.PAD] * (n - len(x)) for x in seqs])

    first = pad([codec.encode(r.first) for r in rows])
    assert all(bool(r.late) == bool(rows[0].late) for r in rows)
    late = pad([[codec.SEP] + codec.encode(r.late) for r in rows]) if rows[0].late else None
    ids = pad([[codec.START] + codec.encode(r.answer) + [codec.END] for r in rows])
    return first, late, ids[:, :-1], ids[:, 1:]


@torch.no_grad()
def dev(model, batches):
    model.eval()
    result = {}
    for key, (x, y, prefix, labels) in batches.items():
        # All steps correct under the reference prefix iff greedy decoding is exact through EOS.
        correct = model(x, y, prefix).argmax(-1).eq(labels) | labels.eq(0)
        result[key] = int(correct.all(1).sum())
    model.train()
    return result


def build(kind, codec, seed):
    torch.manual_seed(seed)
    return make_model(kind, codec.size)


def train(args):
    codec = Codec.from_train()
    model = build(args.kind, codec, args.seed)
    params = sum(p.numel() for p in model.parameters())
    rng = random.Random(args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), foreach=True)
    valid = {k: batch(codec, rows) for k, rows in evaluation(64, "dev").items()}
    prefix = f"{args.kind}-{args.seed}"
    print(prefix, params, torch.__version__, vars(args), flush=True)
    history = []
    since = time.perf_counter()
    elapsed = 0
    losses = []
    for step in range(1, args.steps + 1):
        # Same examples, minibatch order and learning rate for both encoders.
        mode = MODES[(step - 1) % 3]
        rows = [train_example(rng, mode) for _ in range(args.batch)]
        x, y, inp, labels = batch(codec, rows)
        lr = args.lr * min(1.0, step / 100) * (0.55 + 0.45 * math.cos(math.pi * step / args.steps))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        scores = model(x, y, inp)
        loss = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        if step in (10, 50, 100, args.steps) or step % 250 == 0:
            elapsed += time.perf_counter() - since
            entry = {
                "step": step,
                "seconds": round(elapsed, 2),
                "loss": round(sum(losses) / len(losses), 5),
                "dev": dev(model, valid),
            }
            print(json.dumps(entry), flush=True)
            history.append(entry)
            losses.clear()
            since = time.perf_counter()
    meta = {"config": vars(args), "params": params, "torch": str(torch.__version__), "history": history}
    Path(prefix + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    torch.save(dict(model=model.state_dict(), pieces=codec.pieces, **meta), prefix + ".pt")


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    codec = Codec(checkpoint["pieces"])
    model = make_model(checkpoint["config"]["kind"], codec.size)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), codec


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("graph", "dense", "recurrent"))
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.0015)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    train(args)
