"""Measure equal decoding work irrespective of when a model emits EOS."""
import json
from pathlib import Path
from statistics import median

import torch

from architecture.generate import load
from architecture.lex import BOS, EOS
from reports.context_cost import measure, token_tape
from recursive_controller.summarize import ROOT


def main():
    torch.set_num_threads(1)
    names = ("dual", "dual-recursive", "stencil", "rotary")
    prepared = {
        name: load(ROOT / "runs" / f"{name}-17" / "last.pt") for name in names
    }
    vocab = prepared["dual"][1]
    if any(v.tokens != vocab.tokens for _, v, _ in prepared.values()):
        raise ValueError("Vocabulary mismatch")
    tape = token_tape(vocab, Path("broad_mix/cache/broad-train.jsonl"))
    output = {"seed": 17, "threads": 1, "trials": 5, "decode_tokens": 64, "cases": {}}
    for size in (64, 512):
        src = torch.tensor([[BOS, *tape[:size - 2], EOS]])
        for model, _, _ in prepared.values():
            measure(model, src, 64)
        rows = {name: [] for name in names}
        for rep in range(output["trials"]):
            for name in (names if rep % 2 == 0 else names[::-1]):
                rows[name].append(measure(prepared[name][0], src, 64))
        output["cases"][str(size)] = {
            name: {k: round(median(x[k] for x in samples), 4) for k in samples[0]}
            for name, samples in rows.items()
        }
    (ROOT / "timing.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
