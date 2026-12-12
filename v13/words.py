"""Measure whole-word greedy accuracy on the same test blocks as character BPC."""

import argparse
import json
import re
from pathlib import Path

import torch

from corpus import books
from evaluate import blocks
from learn import load

WORD = re.compile(r"(?<=\s)[А-Яа-яЁё]+(?=[\s.,;:!?»])")


def compare(text, predictions):
    """For each word, predictions[i-1] is the argmax after text[:i]."""
    for match in WORD.finditer(text):
        start, end = match.span()
        word = match[0]
        # All argmaxes must agree until the word ends. The precise separator can vary.
        ok = predictions[start - 1 : end - 1] == word and predictions[end - 1] in " \n\t.,;:!?»"
        yield word, ok


@torch.inference_mode()
def score(model, alpha, texts):
    stats = {k: {"correct": 0, "total": 0} for k in ("all", "length_1_4", "length_5_plus")}
    for text in texts:
        for batch in blocks(torch.tensor(alpha.encode(text))):
            predicted = model(batch[:, :-1]).argmax(-1)
            for raw, pred in zip(batch.tolist(), predicted.tolist(), strict=True):
                for word, ok in compare(alpha.decode(raw), alpha.decode(pred)):
                    for key in ("all", "length_1_4" if len(word) < 5 else "length_5_plus"):
                        stats[key]["correct"] += int(ok)
                        stats[key]["total"] += 1
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    texts = list(books("test").values())
    for path in p.parse_args().paths:
        out = score(*load(path), texts)
        print(path.stem, out, flush=True)
        path.with_suffix(".words.json").write_text(json.dumps(out, indent=2) + "\n")
