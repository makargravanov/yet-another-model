"""Isolated scalar gate between aligned and content-only second read."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture import generate, models, train
from architecture.lex import EOS, PAD
from architecture.stencil import StencilMemory

MODEL = "stencil_gate"


class GatedStencil(StencilMemory):
    """Reuse the ordinary local layers, source tape, first read and cache."""

    def __init__(self, vocab, width, inner, dropout=0.0):
        super().__init__(vocab, width, inner, dropout)
        # Exact ordinary initialization and RNG state; sigmoid(0) = 0.5.
        self.weight = nn.Parameter(torch.zeros(1, width))
        self.bias = nn.Parameter(torch.zeros(1))
        self.observe = None
        self.force = None

    def mixture(self, hidden, aligned, scores, tokens):
        if self.force is not None:
            return torch.lerp(aligned, scores.softmax(-1), float(self.force))
        gate = torch.sigmoid(F.linear(hidden, self.weight, self.bias))
        if self.observe is not None:
            active = (tokens != EOS) & (tokens != PAD)
            self.observe.append(gate.detach().squeeze(-1)[active])
        return torch.lerp(aligned, scores.softmax(-1), gate)

    def decode(self, memory, prefixes, state=None, *, expose_positions=False):
        keys, values, valid, summary, address = memory
        hidden = self.drop(self.embedding(prefixes)) + summary
        history = []
        layers = zip(self.local, self.queries, self.project_reads, strict=True)
        for i, (local, query, mix) in enumerate(layers):
            hidden, cache = local(hidden, previous=state[i] if state is not None else None)
            history.append(cache)
            if i == 0:
                position = models.clock_ticks(self.target_rate, hidden, "paced")
                if state is not None:
                    position = position + state[2]
                penalty = 0.25 * (address - position).abs()
            score = (query(hidden) @ keys) * (keys.size(1) ** -0.5)
            masked = score.masked_fill(~valid, -torch.inf)
            attention = (masked - penalty).softmax(-1)
            if i == 1:
                attention = self.mixture(hidden, attention, masked, prefixes)
            hidden = hidden + self.drop(mix(attention @ values))
        logits = self.project(hidden + self.mlp(hidden))
        if expose_positions:
            return logits, address.squeeze(1), position.squeeze(-1)
        return logits, (*history, position[:, -1:])


def build(kind, vocab, width=96, dropout=0.0):
    if kind != MODEL:
        return models.build(kind, vocab, width, dropout)
    with torch.random.fork_rng(devices=[]):
        inner = models.build("stencil", vocab, width, dropout).mlp[1].out_features
    return GatedStencil(vocab, width, inner, dropout)


def load(path):
    with patch.object(generate, "build", build):
        return generate.load(path)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "generate"):
        raise SystemExit("usage: python architecture/stencil_gate.py [train|generate] ...")
    if sys.argv.pop(1) == "generate":
        with patch.object(generate, "build", build):
            generate.main()
        return
    args = train.arguments()
    if args.model != "stencil" or args.address_loss:
        raise ValueError("This ablation requires --model stencil and no address loss")
    args.model = MODEL
    with patch.object(train, "build", build):
        train.main(args)


if __name__ == "__main__":
    main()

