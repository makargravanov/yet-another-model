"""One isolated log-distance read on a local stencil, with the original first read."""
from contextlib import contextmanager
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture import generate, models, train
from architecture.stencil import StencilMemory

MODEL = "stencil_tail"


class TailStencil(StencilMemory):
    """Same parameters, offsets, and clocks. Change only the second penalty."""

    def second_penalty(self, linear):
        return linear.log1p()

    def decode(self, memory, prefixes, state=None, *, expose_positions=False):
        keys, values, valid, summary, address = memory
        hidden = self.drop(self.embedding(prefixes)) + summary
        history = []
        for i, (local, query, mix) in enumerate(zip(self.local, self.queries, self.project_reads)):
            hidden, cache = local(hidden, previous=state[i] if state is not None else None)
            history.append(cache)
            if i == 0:
                position = models.clock_ticks(self.target_rate, hidden, "paced")
                if state is not None:
                    position = position + state[2]
                penalty = 0.25 * (address - position).abs()
            else:
                penalty = self.second_penalty(penalty)
            score = (query(hidden) @ keys) * (keys.size(1) ** -0.5) - penalty
            read = score.masked_fill(~valid, -torch.inf).softmax(-1) @ values
            hidden = hidden + self.drop(mix(read))
        logits = self.project(hidden + self.mlp(hidden))
        if expose_positions:
            return logits, address.squeeze(1), position.squeeze(-1)
        return logits, (*history, position[:, -1:])


def build(kind, vocab, width=96, dropout=0.0):
    if kind != MODEL:
        return models.build(kind, vocab, width, dropout)
    # Use the same budget solver, preserving RNG state exactly, including dropout.
    with torch.random.fork_rng(devices=[]):
        inner = models.build("stencil", vocab, width, dropout).mlp[1].out_features
    return TailStencil(vocab, width, inner, dropout)


@contextmanager
def factories():
    """Only for this synchronous CLI. Keep the shared model registry untouched."""
    original = train.build, generate.build
    train.build = generate.build = build
    try:
        yield
    finally:
        train.build, generate.build = original


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "generate"):
        raise SystemExit("usage: python architecture/tail.py [train|generate] ...")
    action = sys.argv.pop(1)
    with factories():
        if action == "train":
            args = train.arguments()
            if args.model != "stencil" or args.address_loss:
                raise ValueError("This ablation requires --model stencil and no address loss")
            # Save a distinct checkpoint kind, never silently decode as ordinary stencil.
            args.model = MODEL
            train.main(args)
        else:
            generate.main()


if __name__ == "__main__":
    main()
