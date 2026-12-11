import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from adaptive import init, pad, texts
from tasks import test_pairs, train_case


def batch(codec, cases):
    return (
        texts(codec, [row.source for row in cases]),
        texts(codec, [row.question for row in cases]),
        pad([[codec.encode(name)[0] for name in row.path] for row in cases]),
    )


def loss(model, x, question, path):
    slots, table = model.store(x)
    query = model.start(question)
    codes = model.codes()
    length = path.ne(0).sum(1) - 1
    final = torch.zeros_like(query)
    halt_loss, align_loss = 0.0, 0.0
    for i in range(1, path.size(1)):
        query, logit, scores = model.reader.step(query, table, codes)
        last = length.eq(i)
        final = torch.where(last[:, None], query, final)
        halt_loss += (
            F.binary_cross_entropy_with_logits(logit, last.float(), reduction="none") * length.ge(i)
        ).sum()
        align_loss += F.cross_entropy(scores, path[:, i], ignore_index=0, reduction="sum")
    digit = path.gather(1, length[:, None])
    text_loss = decode_loss(model, slots, question, final, digit)
    return text_loss + (halt_loss + 0.5 * align_loss) / length.sum()


def soft_read(model, x, question):
    """No step, intermediate key or depth labels. Mix reads for differentiable training."""
    slots, table = model.store(x)
    query = model.start(question)
    codes = model.codes()
    final = torch.zeros_like(query)
    remaining = torch.ones_like(query[:, :1])
    for step in range(5):
        query, logit, _ = model.reader.step(query, table, codes)
        mass = remaining * logit.sigmoid().unsqueeze(1) if step < 4 else remaining
        final = final + mass * query
        remaining = remaining - mass
    return slots, final


def answer_loss(model, x, question, digit):
    slots, final = soft_read(model, x, question)
    return decode_loss(model, slots, question, final, digit)


def decode_loss(model, slots, question, final, digit):
    memory, mask, _ = model.graph(question, slots, final)
    prefix = torch.cat((torch.ones_like(digit), digit), 1)
    target = torch.cat((digit, torch.full_like(digit, 2)), 1)
    text_loss = F.cross_entropy(model.decode(memory, mask, prefix).flatten(0, 1), target.flatten())
    return text_loss


@torch.no_grad()
def validate(model, data):
    x, q, p = data
    memory, mask, stats = model.answer_state(q, model.store(x))
    output = model.generate(memory, mask, limit=4)
    n = p.ne(0).sum(1) - 1
    match = output[:, 0].eq(p.gather(1, n[:, None]).squeeze(1)) & output[:, 1:2].eq(2).any(1)
    return [int(match.sum()), int((stats["reads"].eq(n) & stats["halted"]).sum())]


def train(args):
    model, codec = init(args.seed)
    rng = random.Random(args.seed)
    opt = torch.optim.AdamW(model.reader.parameters(), lr=0.003)
    dev = [batch(codec, [c for pair in test_pairs(d, 6, 32, "dev") for c in pair]) for d in (0, 2, 4)]
    meta = {
        "config": vars(args),
        "params": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.reader.parameters()),
        "history": [],
    }
    print(meta, flush=True)
    start = time.monotonic()
    for i in range(1, args.steps + 1):
        cases = [train_case(rng) for _ in range(32)]
        opt.zero_grad(set_to_none=True)
        if args.no_path:
            objective = answer_loss(
                model,
                texts(codec, [r.source for r in cases]),
                texts(codec, [r.question for r in cases]),
                texts(codec, [r.answer for r in cases]),
            )
        else:
            objective = loss(model, *batch(codec, cases))
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.reader.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if i in (1, 25, 50, args.steps) or i % 100 == 0:
            row = {
                "step": i,
                "loss": round(objective.item(), 5),
                "seconds": round(time.monotonic() - start, 1),
                "dev": [validate(model, group) for group in dev],
            }
            print(row, flush=True)
            meta["history"].append(row)
    prefix = ("weak" if args.no_path else "reader") + f"-{args.seed}"
    Path(prefix + ".json").write_text(json.dumps(meta, indent=2) + "\n")
    torch.save(dict(model=model.state_dict(), pieces=codec.pieces, **meta), prefix + ".pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=(17, 83), default=17)
    p.add_argument("--no-path", action="store_true")
    p.add_argument("--steps", type=int, default=800)
    torch.set_num_threads(1)
    train(p.parse_args())
