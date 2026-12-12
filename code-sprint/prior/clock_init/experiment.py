"""Clock-rate initialization with the existing combined-dataset trainer.

Launch from the lab root, e.g.
python -m prior.clock_init.experiment balanced 17
"""
import argparse
import math
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import torch

from architecture import train

TRAIN = Path("combined/cache/train.jsonl")
VAL = Path("combined/cache/val.jsonl")
RUNS = Path("prior/runs/clock_init")
MODES = ("random", "unit", "balanced")


def totals(vocab, rows):
    """Count unpadded source ticks vs supervised decoder ticks, training only."""
    source = target = 0
    for row in rows:
        if row.get("split") != "train":
            raise ValueError("the clock ratio must not use validation/test data")
        prompt = row["prompt"]
        slots = vocab.bindings(prompt)
        source += 2 + len(vocab.encode(prompt, slots))  # BOS + prompt + EOS
        target += 1 + len(vocab.encode(row["code"], slots))  # predicts code + EOS
    if not source or not target:
        raise ValueError("empty training split")
    return source, target


def source_bias(source, target):
    """Solve S*r_s = T*r_t with arithmetic mean speed 1.

    The original model maps a logit b to 0.03 + 1.94 * sigmoid(b).
    Opposite biases always sum to two ticks, so there is only one scalar.
    """
    rate = 2 * target / (source + target)
    probability = (rate - 0.03) / 1.94
    if not 0 < probability < 1:
        raise ValueError("requested ratio is outside the original clock range")
    return math.log(probability / (1 - probability))


@torch.no_grad()
def initialize(model, bias):
    """Change two existing projections. Both remain trainable, with no penalty."""
    if model.clock != "clock" or model.cursor:
        raise ValueError("expected the ordinary clock model")
    for layer, offset in ((model.source_rate, bias), (model.target_rate[-1], -bias)):
        layer.weight.zero_()
        layer.bias.fill_(offset)


def settings(mode, seed):
    command = [
        "architecture/train.py", "--train", str(TRAIN), "--val", str(VAL),
        "--out", str(RUNS / f"{mode}-{seed}"), "--model", "clock", "--seed", str(seed),
        "--width", "128", "--symbols", "8", "--batch", "24", "--steps", "1800",
        "--val-every", "300", "--snapshots", "600", "1200", "--threads", "1",
        "--address-loss", "0", "--init", "random",
    ]
    with patch.object(sys, "argv", command):
        return train.arguments()


def run(mode, seed):
    args = settings(mode, seed)
    if mode == "random":
        train.main(args)
        return
    info = {"mode": mode, "bias": 0.0, "fit_cpu_s": 0.0}
    if mode == "balanced":
        # Refit exactly the shared training tokenizer rather than changing the
        # trainer. Count even this duplicate preprocessing in our reported cost.
        start = process_time()
        rows = train.rows(TRAIN)
        texts = [row[k] for row in rows for k in ("prompt", "code")]
        vocab = train.Vocabulary.fit(texts, args.max_tokens, symbols=args.symbols)
        source, target = totals(vocab, rows)
        info.update(source=source, target=target, bias=source_bias(source, target),
                    fit_cpu_s=process_time() - start)
        del rows, texts, vocab

    base_build = train.build

    def build(*pos, **kwargs):
        model = base_build(*pos, **kwargs)
        start = process_time()
        initialize(model, info["bias"])
        info["set_cpu_s"] = process_time() - start
        return model

    # Process-local, scoped constructor substitution. Everything else,
    # including optimizer, training order, and serialization, is untouched.
    args.clock_start = info
    with patch.object(train, "build", build):
        train.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("seed", type=int)
    cli = parser.parse_args()
    run(cli.mode, cli.seed)
