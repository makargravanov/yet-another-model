"""Train matched-data controls and test exact answers, including EOS."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import torch
from torch.nn import functional as F
from memory import MODES, WordMemory, links

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from mixed_data import ALPHABET, make_examples  # noqa: E402
from models import Transformer  # noqa: E402


class AttentionControl(Transformer):
    def forward(self, tokens, edges, mode):
        return super().forward(tokens)


def build(mode):
    if mode == "transformer":
        model = AttentionControl(len(CHARS), width=48)
        torch.nn.init.normal_(model.embedding.weight, std=0.15)
        return model
    return WordMemory(len(CHARS))


CHARS = "\0" + ALPHABET
IDS = {c: i for i, c in enumerate(CHARS)}


def encode(rows):
    # All losses up to the last prompt character are masked. Inputs end
    # at the true answer, targets include EOS. See the causal prefix tests.
    width = max(len(p + a) for _, p, a in rows)
    tokens, edges, targets = [], [], []
    for _, prompt, answer in rows:
        text = prompt + answer
        pad = width - len(text)
        ids = [IDS[c] for c in text]
        tokens.append(ids + [0] * pad)
        edges.append(links(text) + [[0] * 4] * pad)
        targets.append([-100] * (len(prompt) - 1) + ids[len(prompt):] + [0] + [-100] * pad)
    return tuple(torch.tensor(x, dtype=torch.long) for x in (tokens, edges, targets))


def swapped(rows):
    """Reverse the two values in each original story; keep the question."""
    out = []
    for i, (kind, prompt, answer) in enumerate(rows):
        other = rows[i ^ 2][2]
        flip = {answer: other, other: answer}
        changed = re.sub(r"\w+", lambda m: flip.get(m[0], m[0]), prompt)
        assert changed != prompt
        out.append((kind, changed, other))
    return out


def group(row):
    kind, prompt, _ = row
    if kind == "qa":
        return "value_first" if prompt.startswith("Сегодня") else "key_first"
    return "copy" if prompt.count(" = ") == 3 else "direct"


@torch.no_grad()
def correct(model, mode, batch):
    # For a causal model greedy decoding is exactly correct iff every gold
    # prefix predicts the next gold symbol, including EOS. No candidate list.
    hits = []
    for x, edges, y in zip(*(part.split(64) for part in batch)):
        pred = model(x, edges, mode).argmax(-1)
        hits.extend(((pred == y) | (y == -100)).all(1).tolist())
    return hits


def scores(rows, hits, flipped=None):
    results = {}
    for i, row in enumerate(rows):
        for label in (row[0], group(row), "overall"):
            r = results.setdefault(label, dict(correct=0, total=0, both=0, pairs=0))
            r["correct"] += hits[i]
            r["total"] += 1
            if i % 4 < 2:
                both = hits[i] and hits[i+2]
                r["pairs"] += 1
                r["both"] += both
                if flipped is not None:
                    r.setdefault("both_before_and_after_swap", 0)
                    r["both_before_and_after_swap"] += both and flipped[i] and flipped[i+2]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "transformer"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = f"{args.mode}-{args.seed}"
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = build(args.mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    train = make_examples(501, "train", 16384)
    val = make_examples(502, "val", 512)
    data, dev = encode(train), encode(val)
    indices = torch.randint(len(train), (args.steps, args.batch),
                            generator=torch.Generator().manual_seed(args.seed + 500))
    report = dict(mode=args.mode, seed=args.seed, steps=args.steps, batch=args.batch,
                  torch=torch.__version__, train_examples=len(train), curve=[],
                  data_sha256=hashlib.sha256(repr(train).encode()).hexdigest(),
                  order_sha256=hashlib.sha256(repr(indices.tolist()).encode()).hexdigest())
    cpu = 0.0
    for step, ids in enumerate(indices, start=1):
        start = time.process_time()
        x, edges, y = (t[ids] for t in data)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, edges, args.mode)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        cpu += time.process_time() - start
        if step % 300 == 0 or step == args.steps:
            metrics = scores(val, correct(model, args.mode, dev))
            report["curve"].append(dict(step=step, cpu=cpu, val=metrics))
            print(name, step, round(cpu, 1), metrics["overall"], flush=True)
    report["active_params"] = sum(p.numel() for p in model.parameters() if p.grad is not None)
    test = make_examples(503, "test", 1024)
    fixed, flipped = encode(test), encode(swapped(test))
    report["test"] = scores(test, correct(model, args.mode, fixed),
                            correct(model, args.mode, flipped))
    if args.mode in ("now", "later"):
        report["no_read"] = scores(test, correct(model, "gru", fixed))
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=2))
    torch.save(dict(mode=args.mode, chars=CHARS, weights=model.state_dict()),
               args.out / f"{name}.pt")
    print(name, "test", report["test"], flush=True)


if __name__ == "__main__":
    main()
