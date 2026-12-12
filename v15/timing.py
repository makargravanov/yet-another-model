"""CPU streaming microbenchmark on paired validation windows. Does not time model loading."""

import json
import statistics
import time
from contextlib import chdir

import torch

from adaptive import ROOT

# isort: split
from corpus import books
from generate import Session
from memory import OLD

from evaluate15 import create


@torch.inference_mode()
def benchmark():
    with chdir(OLD):
        text = next(iter(books("dev").values()))
    windows = [text[i : i + 96] for i in range(200, 200 + 8 * 1000, 1000)]
    n = sum(map(len, windows))
    modes = ("force2", "adaptive", "fixed", "free")
    stats = {"symbols_per_pass": n, "metric": "microseconds of process CPU per symbol", "seeds": {}}
    for seed in (17, 83):
        nets = {name: create(name, seed) for name in modes}
        for args in nets.values():
            Session(*args).feed(windows[0])
        timings = {k: [] for k in modes}
        for iteration in range(8):
            i = iteration % len(modes)
            for mode in modes[i:] + modes[:i]:
                start = time.process_time()
                for window in windows:
                    Session(*nets[mode]).feed(window)
                timings[mode].append(round((time.process_time() - start) * 1e6 / n, 3))
        stats["seeds"][str(seed)] = timings
        print(seed, {k: statistics.median(v) for k, v in timings.items()}, flush=True)
    stats["mean_of_medians"] = {
        k: round(statistics.mean(statistics.median(row[k]) for row in stats["seeds"].values()), 3)
        for k in modes
    }
    (ROOT / "results" / "timing.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    benchmark()
