"""Measure process CPU (not elapsed time) for the same updates on one thread."""

import json
import random
import time
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from corpus import MODES, Codec, train_example
from run import batch, build


def measure(kind, codec, data):
    model = build(kind, codec, 17)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, betas=(0.9, 0.98), foreach=True)
    costs = []
    for x, y, prefix, labels in data:
        start = time.process_time()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x, y, prefix).flatten(0, 1), labels.flatten(), ignore_index=0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        costs.append((time.process_time() - start) * 1000)
    # First 6 updates warm up kernels. Each bundle covers all 3 tasks.
    per_step = median(sum(costs[i : i + 3]) / 3 for i in range(6, len(costs), 3))
    model.eval()
    encode = {}
    with torch.inference_mode():
        for n in (16, 64, 128, 256):
            sample = torch.randint(4, codec.size, (16, n))
            times = []
            for _ in range(12):
                start = time.process_time()
                model.observe(sample)
                times.append(1000 * (time.process_time() - start))
            encode[n] = round(median(times[2:]), 3)
    return {"train_ms": round(per_step, 3), "encode_ms": encode}


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng = random.Random(17)
    c = Codec.from_train()
    batches = [batch(c, [train_example(rng, mode) for _ in range(32)]) for mode in MODES * 18]
    stats = {kind: measure(kind, c, batches) for kind in ("dense", "graph", "recurrent")}
    print(stats)
    Path("speed.json").write_text(json.dumps(stats, indent=2) + "\n")
