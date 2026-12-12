"""Audit all six held-out operation pairs across every name and argument."""

import argparse
import itertools
import json

import torch

from memory import ROOT, State, load

# isort: split
from mixed import FUNCS, NAMES, OPS, function_example, split
from tasks import measure

from benchmark import checkpoint


def suite():
    return [
        [function_example(f, a, i, (i + 1) % len(OPS)) for f, a in itertools.product(FUNCS, NAMES)]
        for i in range(len(OPS))
    ]


@torch.inference_mode()
def rollout(net, alpha, prompts, limit=64):
    """Feed only each prompt, then feed the model's own argmax, including after errors."""
    ids = [alpha.encode(p) for p in prompts]
    width = max(map(len, ids))
    lengths = torch.tensor(list(map(len, ids)))
    data = torch.tensor([p + [0] * (width - len(p) + limit) for p in ids])
    state = State()
    for pos in range(width + limit - 1):
        next_id = net.scan(data[:, pos : pos + 1], state)[:, 0].argmax(-1)
        data[:, pos + 1] = torch.where(lengths <= pos + 1, next_id, data[:, pos + 1])
    for row, start in zip(data.tolist(), lengths.tolist(), strict=True):
        text = alpha.decode(row[start : start + limit])
        yield "".join(text.splitlines(keepends=True)[:2])


def audit(version, stage, seed):
    net, alpha = load(checkpoint(version, stage, seed))
    label = f"{version}-{stage}-{seed}"
    cases = suite()
    out = []
    for i, group in enumerate(cases):
        item = measure(net, alpha, [[row] for row in group])
        item["operations"] = [OPS[i][0], OPS[(i + 1) % len(OPS)][0]]
        if version == "v14":
            generated = list(rollout(net, alpha, [row[0] for row in group]))
            results = [
                {
                    "input": p,
                    "expected": a,
                    "generated": result,
                    "exact": result == a,
                    "v13_test_subset": split(a) == "test",
                }
                for (p, _, a), result in zip(group, generated, strict=True)
            ]
            assert item["correct"] == sum(r["exact"] for r in results)
            item["outputs"] = results
        out.append(item)
    print(label, [r["correct"] for r in out], flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{label}.pairs.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("mixed", "balanced"))
    args = p.parse_args()
    torch.set_num_threads(1)
    for stage in [args.stage] if args.stage else ["mixed", "balanced"]:
        for version in ("v13", "v14"):
            for seed in (17, 83):
                audit(version, stage, seed)
