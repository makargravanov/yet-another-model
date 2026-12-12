"""Give rotary controls the same public source anchor as the stencil."""
import argparse
import json
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture import anchor_eval as experiment
from architecture.common import fingerprint


def recenter_key(cross, key, excess):
    """R(-d) @ R(i) k = R(i-d) k; allow negative positions before the anchor."""
    cosine = cross.cos.index_select(0, excess)[:, None, None, :]
    sine = cross.sin.index_select(0, excess)[:, None, None, :]
    a, b = key.chunk(2, dim=-1)
    return torch.cat((a*cosine + b*sine, b*cosine - a*sine), dim=-1)


class RotaryAnchor:
    def __init__(self, base, excess):
        if not base.rotary:
            raise ValueError("This comparator needs rotary keys")
        self.base = base
        self.decode = base.decode
        self.excess = torch.as_tensor(excess, dtype=torch.long)

    def encode(self, prompts):
        memory = self.base.encode(prompts)
        tapes, mask = memory[:2]
        d = self.excess.to(prompts.device)
        if d.shape != (len(prompts),):
            raise ValueError("Expected one offset per sequence")
        centered = [(recenter_key(layer.cross, key, d), value)
                    for (key, value), layer in zip(tapes, self.base.decoder, strict=True)]
        if not self.base.clock:
            return centered, mask
        address = memory[-1]
        delta = address.gather(-1, d[:, None, None]) - address[..., :1]
        return centered, mask, address - delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(17, 83), required=True)
    parser.add_argument("--rotary", type=Path, required=True)
    parser.add_argument("--rclock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", type=Path, default=experiment.RUN/"signature-anchor")
    args = parser.parse_args()
    torch.set_num_threads(1)
    here = experiment.HERE
    report = dict(plan_sha256=fingerprint(here / "ANCHOR_CONTROL_PLAN.md"),
                  prompt_plan_sha256=fingerprint(here / "ANCHOR_PLAN.md"),
                  batch=experiment.stress.BATCH, cap=experiment.stress.CAP,
                  split="validation only", seed=args.seed, settings={})
    for folder, kind in ((args.rotary, "rotary"), (args.rclock, "rclock")):
        report["settings"][kind] = experiment.run_one(
            args.seed, folder, kind, 128, args.local, wrapper=RotaryAnchor)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

