"""Answer-only experiment: matched data and seeds, held-out layouts and gaps."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from span_data import ALPHABET, SCENARIOS, examples, swapped
from span_model import build, trace

CHARS = "\0" + ALPHABET
IDS = {c: i for i, c in enumerate(CHARS)}


def inputs(texts):
    width = max(map(len, texts))
    traces = list(map(trace, texts))
    words = max(len(p) for p, _ in traces)
    tokens = [[IDS[c] for c in s] + [0]*(width-len(s)) for s in texts]
    tables = [[row + [0]*(words-len(row)) for row in t] for t in traces]
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(tables, dtype=torch.long)


def encode(rows):
    x, table = inputs([p+a for p, a in rows])
    y = torch.full_like(x, -100)
    for i, (p, a) in enumerate(rows):
        y[i, len(p)-1:len(p+a)-1] = x[i, len(p):len(p+a)]
        y[i, len(p+a)-1] = 0
    return x, table, y


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    assert checkpoint["chars"] == CHARS
    mode = checkpoint["mode"]
    model = build(mode, len(CHARS))
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), mode


@torch.no_grad()
def generate(model, mode, prompts, max_steps=12):
    """Greedy character generation with no answer list or supplied prefix."""
    outputs, ended = [""] * len(prompts), [False] * len(prompts)
    for start in range(0, len(prompts), 64):
        active = list(range(start, min(start+64, len(prompts))))
        for _ in range(max_steps):
            if not active:
                break
            texts = [prompts[i] + outputs[i] for i in active]
            x, table = inputs(texts)
            logits = model(x, table, mode)
            codes = logits[torch.arange(len(texts)), torch.tensor(list(map(len, texts)))-1].argmax(1)
            for i, code in zip(active, codes.tolist()):
                if code == 0:
                    ended[i] = True
                else:
                    outputs[i] += CHARS[code]
            active = [i for i in active if not ended[i]]
    return outputs, ended


@torch.no_grad()
def correct(model, mode, dataset):
    hits = []
    for x, table, y in zip(*(part.split(64) for part in dataset)):
        if mode == "wrong_key":
            # Same length/word count within each pair. The token sequence
            # stays intact but reads point to the OTHER question's key.
            partner = table[torch.arange(len(table)) ^ 1]
            assert torch.equal(table[:, 0], partner[:, 0])
            table = partner
        pred = model(x, table, mode).argmax(-1)
        hits.extend(((pred == y) | (y == -100)).all(1).tolist())
    return hits


def metrics(hits):
    return {"correct": sum(hits), "total": len(hits), "both": sum(a and b for a,b
            in zip(hits[::2], hits[1::2])), "pairs": len(hits)//2}


def train(args):
    torch.manual_seed(args.seed)
    model = build(args.mode, len(CHARS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rows = examples("train", 16384)
    data = encode(rows)
    validation = encode(examples("val", 512))
    order = torch.randint(len(rows), (args.steps, 32),
                          generator=torch.Generator().manual_seed(args.seed + 500))
    report = dict(mode=args.mode, seed=args.seed, steps=args.steps, batch=32,
                  torch=torch.__version__, train_examples=len(rows), curve=[],
                  data_sha256=hashlib.sha256(repr(rows).encode()).hexdigest(),
                  order_sha256=hashlib.sha256(repr(order.tolist()).encode()).hexdigest())
    cpu = 0.0
    for step, ids in enumerate(order, 1):
        start = time.process_time()
        x, table, y = (t[ids] for t in data)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, table, args.mode)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        cpu += time.process_time() - start
        if step % 300 == 0 or step == args.steps:
            val = metrics(correct(model, args.mode, validation))
            report["curve"].append(dict(step=step, cpu=cpu, validation=val))
            print(args.mode, args.seed, step, round(cpu, 1), val, flush=True)
    report["active_params"] = sum(p.numel() for p in model.parameters() if p.grad is not None)
    root = args.out / f"{args.mode}-{args.seed}"
    torch.save(dict(mode=args.mode, weights=model.state_dict(), chars=CHARS), root.with_suffix(".pt"))
    root.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("later", "span", "transformer", "timing"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    train(args)
