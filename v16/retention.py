"""Check that the new pathway preserves other abilities of the text-only model."""

import argparse
import json
import math
from contextlib import chdir
from pathlib import Path

import torch

from bench16 import measure
from session16 import Session
from workspace import ROOT, load

# isort: split
from corpus import books
from dataset import eval_sets
from memory import OLD


@torch.inference_mode()
def probe(net, alpha):
    # The same 64 windows from each held-out book in both conditions.
    with chdir(OLD):
        texts = books("test")
    windows = []
    for text in texts.values():
        for index in range(64):
            start = index * (len(text) - 97) // 63
            windows.append(alpha.encode(text[start : start + 97]))
    data = torch.tensor(windows)
    total = base = 0.0
    for seq in data.split(16):
        stream = Session(net, alpha)
        for pos in range(96):
            stream.ingest(seq[:, pos : pos + 1])
            target = seq[:, pos + 1 : pos + 2]
            base -= stream.probabilities().gather(1, target).sum().item()
            stream.think(4)
            total -= stream.probabilities().gather(1, target).sum().item()
    denom = 96 * len(windows) * math.log(2)
    return {"count": 96 * len(windows), "base_bpc": base / denom, "v16_bpc": total / denom}


def run(path):
    net, alpha = load(path)
    sets = eval_sets()
    out = {}
    for task in ("write_known", "write_novel", "story_3"):
        out[task] = measure(net, alpha, sets[task])
        print(path.stem, task, out[task]["hits"], flush=True)
    out["prose"] = probe(net, alpha)
    print(path.stem, out["prose"], flush=True)
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    (dest / (path.stem + ".retention.json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    torch.set_num_threads(1)
    for path in p.parse_args().paths:
        run(path)
