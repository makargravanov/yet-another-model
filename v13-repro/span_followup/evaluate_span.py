"""Out-of-distribution probes, free generation, control interventions."""
import json
from pathlib import Path
import sys

import torch

from span_exp import SCENARIOS, correct, encode, examples, generate, load, metrics, swapped


def score(hits, n):
    base, flipped = hits[:n], hits[n:]
    result = metrics(base)
    result["swapped_correct"] = sum(flipped)
    result["all_four"] = sum(all(base[i:i+2]) and all(flipped[i:i+2]) for i in range(0,n,2))
    return result


def examples_by_outcome(rows, hits, outputs, ended):
    samples = {}
    n = len(rows)//2
    for i in range(0, n, 2):
        test = [i, i+1, i+n, i+n+1]
        key = "all_four" if all(hits[j] for j in test) else "error"
        if key not in samples:
            samples[key] = [dict(prompt=rows[j][0], answer=rows[j][1], predicted=outputs[j],
                                 eos=ended[j]) for j in test]
    return samples


def evaluate(path):
    model, mode = load(path)
    report = {}
    for layout in SCENARIOS:
        base = examples("test", 1024, layout)
        rows = base + swapped(base)
        data = encode(rows)
        outputs, ended = generate(model, mode, [p for p, _ in rows])
        hits = [eos and pred == a for eos, pred, (_, a) in zip(ended, outputs, rows)]
        assert hits == correct(model, mode, data)
        result = score(hits, len(base))
        result["missing_eos"] = ended.count(False)
        result["samples"] = examples_by_outcome(rows, hits, outputs, ended)
        if mode == "span":
            result["ablate"] = {m: score(correct(model, m, data), len(base))
                                for m in ("window", "uniform", "timing", "wrong_key", "no_read")}
        report[layout] = result
        print(path.name, layout, result["correct"], result["all_four"], flush=True)
    path.with_suffix(".test.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for path in map(Path, sys.argv[1:]):
        evaluate(path)
