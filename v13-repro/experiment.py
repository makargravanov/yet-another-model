"""Reproducible, matched-data comparison. All sampling uses independent RNGs."""
import argparse
import json
import math
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from corpus import BookWindows, Vocabulary, read
from models import build, predict


def loss(logits, targets, reduction="mean"):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction=reduction)


@torch.no_grad()
def score(model, kind, windows, n=24):
    model.eval()
    rng = torch.Generator().manual_seed(908)
    total = correct = count = 0
    for _ in range(n):
        tokens = windows.batch(rng, 16)
        y = tokens[:, 1:]
        pred = predict(model, kind, tokens[:, :-1])
        total += loss(pred, y, "sum").item()
        correct += (pred.argmax(-1) == y).sum().item()
        count += y.numel()
    model.train()
    return {"bpc": total / count / math.log(2), "accuracy": correct / count, "characters": count}


@torch.no_grad()
def complete(model, kind, vocab, prompt, count, temperature=0, seed=13):
    rng = torch.Generator().manual_seed(seed)
    tokens = vocab.encode(prompt).unsqueeze(0)
    segment = []
    state = None
    for i in range(count):
        if kind == "transformer":
            logits = model(tokens[:, -128:])
        else:
            logits, state = model(tokens if i == 0 else tokens[:, -1:], state,
                                  edges=kind == "graph", carry=True)
        last = logits[0, -1].clone()
        last[1] = -torch.inf
        if temperature > 0:
            last[0] = -torch.inf
            top, ids = last.topk(12)
            next_id = ids[torch.multinomial((top / temperature).softmax(-1), 1, generator=rng)]
        else:
            next_id = last.argmax().reshape(1)
        if int(next_id) == 0:
            break
        segment.append(int(next_id))
        tokens = torch.cat((tokens, next_id.reshape(1, 1)), dim=1)
    return vocab.decode(segment)


def configure():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="directory with the original Tolstoy .txt files")
    parser.add_argument("--kind", choices=("graph", "transformer", "gru"), required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--resume", type=Path, help="checkpoint of the same model for mixed tuning")
    return parser.parse_args()


def main():
    args = configure()
    import string
    if args.resume:
        from mixed_data import ALPHABET, make_examples
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    books = read(args.corpus)
    vocab = Vocabulary([entry[1] for entry in books["train"]], string.printable + "ёЁ")
    if args.resume and not set(ALPHABET) <= set(vocab.chars):
        raise ValueError("the mixed corpus contains unknown characters")
    kind = args.kind
    model = build(kind, len(vocab.chars))
    stock = {split: [BookWindows([book], vocab) for book in books[split]] for split in ("val", "test")}
    train = BookWindows(books["train"], vocab)
    rng = torch.Generator().manual_seed(120_000 + args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    phase = "mixed" if args.resume else "prose"
    prefix = args.out / f"{phase}-{kind}-{args.seed}"
    if args.resume:
        checkpoint = torch.load(args.resume, weights_only=True)
        assert checkpoint["vocab"] == vocab.chars and checkpoint["kind"] == kind
        model.load_state_dict(checkpoint["weights"])
        mixed_train = make_examples(args.seed + 500, "train", 12000)
        mixed_val = make_examples(908, "val", 96)
        mixed_test = make_examples(909, "test", 160)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002 if not args.resume else 0.0007)
    report = {
        "seed": args.seed, "kind": kind, "phase": phase, "batch": args.batch, "context": 128,
        "params": sum(x.numel() for x in model.parameters()), "threads": args.threads,
        "books": {split: [[name, len(work), sha] for name, work, sha in group] for split, group in books.items()},
        "curve": [],
    }
    clock = 0.0
    for step in range(1, args.steps + 1):
        start = time.process_time()
        if args.resume and step % 4:
            ids = torch.randint(len(mixed_train), (args.batch,), generator=rng)
            items = [mixed_train[int(i)] for i in ids]
            width = max(len(prompt) + len(answer) for _, prompt, answer in items)
            assert width <= 128
            x = torch.zeros(args.batch, width, dtype=torch.long)
            y = torch.full_like(x, -100)
            for i, (_, prompt, answer) in enumerate(items):
                seq = vocab.encode(prompt + answer + "\0")
                assert len(seq) <= 129
                x[i, :len(seq)-1] = seq[:-1]
                y[i, len(prompt)-1:len(seq)-1] = seq[len(prompt):]
        else:
            samples = train.batch(rng, args.batch)
            x, y = samples[:, :-1], samples[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        objective = loss(predict(model, kind, x), y)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        clock += time.process_time() - start
        if step == 1 or step % 125 == 0 or step == args.steps:
            metrics = {"step": step, "cpu_seconds": clock, "val": score(model, kind, stock["val"][0], 12)}
            if args.resume:
                metrics["tasks"] = tasks(model, kind, vocab, mixed_val)
            report["curve"].append(metrics)
            print(json.dumps(metrics), flush=True)
            out = prefix.with_suffix(".json")
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            if not args.resume and step > 1:
                torch.save(model.state_dict(), args.out / f"{prefix.name}-step{step}.pt")
    report["test"] = {
        name: score(model, kind, data)
        for (name, _, _), data in zip(books["test"], stock["test"])
    }
    if kind == "graph":
        report["test_edges_disabled"] = {
            name: score(model, "gru", data)
            for (name, _, _), data in zip(books["test"], stock["test"])
        }
        report["stream_max_logit_delta"] = stream_check(model, stock["val"][0])
    prompts = ["В комнате было тихо, и вдруг", "Она посмотрела на него и сказала:"]
    report["samples"] = [[p, complete(model, kind, vocab, p, 92, 0.75)] for p in prompts]
    if args.resume:
        report["tasks"] = tasks(model, kind, vocab, mixed_test, examples=True)
    prefix.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    torch.save({"weights": model.state_dict(), "vocab": vocab.chars, "kind": kind}, prefix.with_suffix(".pt"))


@torch.no_grad()
def stream_check(model, windows):
    x = windows.batch(torch.Generator().manual_seed(192), 3)[:, :-1]
    full = model(x)
    chunks = []
    state = None
    for chunk in x.split(19, dim=1):
        logits, state = model(chunk, state, carry=True)
        chunks.append(logits)
    return (full - torch.cat(chunks, 1)).abs().max().item()


def tasks(model, kind, vocab, records, examples=False):
    results = {}
    hits = []
    for family, prompt, expected in records:
        observed = complete(model, kind, vocab, prompt, 24).strip()
        row = results.setdefault(family, {"correct": 0, "total": 0, "both": 0, "pairs": 0, "examples": []})
        hit = observed == expected
        hits.append(hit)
        row["correct"] += hit
        row["total"] += 1
        if examples and len(row["examples"]) < 4:
            row["examples"].append([prompt, expected, observed])
    for i in range(0, len(records), 4):
        for j in (i, i + 1):
            family = records[j][0]
            assert family == records[j + 2][0]
            results[family]["pairs"] += 1
            results[family]["both"] += hits[j] and hits[j + 2]
    return results


if __name__ == "__main__":
    main()
