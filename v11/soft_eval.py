"""Measure the answer-only objective in the same soft mode used for training."""

import json
from pathlib import Path

import torch

from adaptive import load, texts
from check import groups
from tasks import test_pairs
from train import soft_read


@torch.inference_mode()
def measure(model, codec, depth):
    correct = 0
    for pairs in groups(test_pairs(depth)):
        src = texts(codec, [p[0].source for p in pairs])
        q = texts(codec, [r.question for pair in pairs for r in pair])
        slots, final = soft_read(model, src.repeat_interleave(2, dim=0), q)
        memory, mask, _ = model.graph(q, slots, final)
        ids = model.generate(memory, mask)
        correct += sum(
            seq[:2] == [codec.encode(r.answer)[0], codec.END]
            for seq, r in zip(ids.tolist(), [r for pair in pairs for r in pair])
        )
    return correct


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {}
    for seed in (17, 83):
        model, codec = load(f"weak-{seed}.pt")
        results[seed] = {d: measure(model, codec, d) for d in (0, 1, 2, 3, 4, 10)}
    print(results)
    Path("soft.json").write_text(json.dumps(results, indent=2) + "\n")
