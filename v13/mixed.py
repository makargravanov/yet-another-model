"""Optional second experiment: same next-character model, same text interface for every task."""

import argparse
import hashlib
import math
import random
import time

import torch
from torch.nn import functional as F

from corpus import Sampler, books
from learn import batch_loss, load, save

PEOPLE = ["Ани", "Лены", "Иры", "Оли", "Зои", "Веры", "Димы", "Пети", "Саши", "Коли", "Вани", "Миши"]
ANIMALS = ["кот", "пёс", "волк", "слон", "гусь", "тигр", "лев", "ёж", "бык", "кит"]
NAMES = list("xyzabnkv")
FUNCS = ["calc", "solve", "change", "apply", "update", "count", "f", "work"]
OPS = [
    ("удвой", "({} * 2)"),
    ("прибавь три", "({} + 3)"),
    ("вычти два", "({} - 2)"),
    ("возьми модуль", "abs({})"),
    ("смени знак", "(-{})"),
    ("возведи в квадрат", "({} ** 2)"),
]


def split(text):
    return "test" if hashlib.sha256(text.encode()).digest()[0] < 51 else "train"


def pair(rng, kind, part, width=2):
    while True:
        if kind == "story":
            names = rng.sample(PEOPLE, width)
            values = rng.sample(ANIMALS, width)
            facts = " ".join(f"У {name} {value}." for name, value in zip(names, values)) + "\n"
            questions = [(facts, f"Кто у {name}? ", value + ".\n") for name, value in zip(names, values)]
        elif kind == "code":
            names = rng.sample(NAMES, width)
            values = rng.sample("0123456789", width)
            facts = "".join(f"{name} = {value}\n" for name, value in zip(names, values))
            questions = [(facts, f"print({name})\n", value + "\n") for name, value in zip(names, values)]
        else:
            raise ValueError(kind)
        if split(facts) == part:
            return questions


def function_example(name, arg, i, j):
    a, op1 = OPS[i]
    b, op2 = OPS[j]
    prompt = f"{name}({arg}): {a}, {b}.\n"
    ans = f"def {name}({arg}):\n    return {op2.format(op1.format(arg))}\n"
    return prompt, "", ans


def write(rng, part, unseen=False):
    while True:
        name, arg = rng.choice(FUNCS), rng.choice(NAMES)
        i, j = rng.choices(range(len(OPS)), k=2)
        if ((i + 1) % len(OPS) == j) != unseen:
            continue
        row = function_example(name, arg, i, j)
        if split(row[2]) == part:
            return row


def examples(rng, kind, count, part="train", width=2, unseen=False):
    rows = {}
    while len(rows) < count:
        group = [write(rng, part, unseen)] if kind == "write" else pair(rng, kind, part, width)
        rows[group[0][0]] = group
    return list(rows.values())


def labeled(alpha, groups):
    rows = [row for group in groups for row in group]
    encoded = [alpha.encode(f + q + a) for f, q, a in rows]
    n = max(map(len, encoded))
    assert n <= 97
    data = torch.tensor([s + [0] * (n - len(s)) for s in encoded])
    mask = torch.arange(1, n)[None, :]
    first = torch.tensor([len(f + q) for f, q, _ in rows])[:, None]
    last = torch.tensor(list(map(len, encoded)))[:, None]
    labels = data[:, 1:].masked_fill((mask < first) | (mask >= last), -100)
    return data[:, :-1], labels


def adapt(kind, seed, steps):
    model, alpha = load(f"{kind}-{seed}.pt")
    model.train()
    rng = random.Random(995 + seed)
    sampler = Sampler(alpha, list(books("train").values()), 3455 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.98), foreach=True)
    stats = {"kind": kind, "seed": seed, "steps": steps, "base": f"{kind}-{seed}.pt", "history": []}
    start = time.process_time()
    losslog = {}
    for step in range(1, steps + 1):
        task = ("story", "literature", "code", "literature", "write", "literature")[(step - 1) % 6]
        opt.param_groups[0]["lr"] = 0.0009 * (0.6 + 0.4 * math.cos(math.pi * step / steps))
        opt.zero_grad(set_to_none=True)
        if task == "literature":
            loss = batch_loss(model, sampler.sample(12, 96))
        else:
            x, y = labeled(alpha, examples(rng, task, 16 if task == "write" else 12))
            pred = model(x)
            loss = F.cross_entropy(pred.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losslog.setdefault(task, []).append(loss.item())
        if step % 150 == 0 or step == steps:
            entry = {
                "step": step,
                "cpu": round(time.process_time() - start, 2),
                "loss": {k: round(sum(v) / len(v), 5) for k, v in losslog.items()},
            }
            print(kind, entry, flush=True)
            stats["history"].append(entry)
            losslog.clear()
    save(f"mixed-{kind}-{seed}", model, alpha, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("graph", "transformer", "gru"))
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    torch.set_num_threads(1)
    adapt(args.kind, args.seed, args.steps)
