"""Disable learned gate decisions individually at inference, without retraining."""

import json

import torch

from memory import ROOT, load

# isort: split
from tasks import measure

from benchmark import checkpoint, tests


def override(mode):
    def edit(module, inputs, out):
        result = out.clone()
        if mode == "always_switch":
            result[..., 0] = 100.0
        elif mode == "half_switch":
            result[..., 0] = 0.0
        elif mode == "half_write":
            result[..., 2:] = 0.0
        elif mode == "always_read":
            result[..., 1] = 100.0
        else:
            raise ValueError(mode)
        return result

    return edit


def run(seed):
    net, alpha = load(checkpoint("v14", "balanced", seed))
    groups = tests()
    out = {}
    for mode in ("full", "always_switch", "half_switch", "half_write", "always_read", "no_read"):
        handle = None
        if mode not in ("full", "no_read"):
            handle = net.gates.register_forward_hook(override(mode))
        try:
            scores = {}
            for name in (
                "spaces_1",
                "spaces_4",
                "spaces_8",
                "spaces_16",
                "story_2",
                "write_known",
                "write_novel",
            ):
                result = measure(net, alpha, groups[name], cut=mode == "no_read")
                scores[name] = {k: result[k] for k in ("correct", "total", "all_correct", "groups")}
            out[mode] = scores
            print(seed, mode, {k: v["correct"] for k, v in scores.items()}, flush=True)
        finally:
            if handle is not None:
                handle.remove()
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    (dest / f"gates-{seed}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in (17, 83):
        run(seed)
