"""Audit genuine learned early exits, including delayed input and the overwrite failure."""

import argparse
import json
from pathlib import Path

import torch

from bench16 import encode, measure, packed, scenarios
from session16 import Session
from workspace import ROOT, load, load_stopper


@torch.inference_mode()
def automatic(net, alpha, stopper, groups, precompute=False):
    rows = [row for group in groups for row in group]
    hits = []
    count = []
    exhausted = []
    before = []
    for idx in packed(rows):
        session = Session(net, alpha)
        if precompute:
            session.ingest(encode(alpha, [rows[i][0] for i in idx]))
            before.extend(session.settle(stopper)[0].tolist())
            session.ingest(encode(alpha, [rows[i][1] for i in idx]))
        else:
            session.ingest(encode(alpha, [rows[i][0] + rows[i][1] for i in idx]))
        # Each character comes solely from the current distribution, no teacher forcing.
        current = []
        for j in range(2):
            steps, capped = session.settle(stopper)
            if j == 0:
                count.extend(steps.tolist())
                exhausted.extend(capped.tolist())
            ids = session.probabilities().argmax(-1)
            current.append(ids)
            session.ingest(ids[:, None])
        pred = torch.stack(current, dim=-1)
        target = encode(alpha, [rows[i][2] for i in idx])
        hits.extend((pred == target).all(-1).tolist())
    return {
        "n": len(rows),
        "hits": sum(hits),
        "mean_steps_first": sum(count) / len(count),
        "histogram_first": torch.bincount(torch.tensor(count), minlength=11)[1:].tolist(),
        "capped_first": sum(exhausted),
        "mean_before": sum(before) / len(count),
    }


def run(path):
    sets = scenarios()
    net, alpha = load(path)
    stopper = load_stopper(path)
    results = {}
    for name in (
        "ask_0",
        "ask_1",
        "ask_2",
        "ask_3",
        "extra_4",
        "extra_6",
        "extra_8",
        "fresh",
        "copy_and_reassign",
    ):
        results[name] = automatic(net, alpha, stopper, sets[name])
    delayed = []
    for group in sets["copy_and_reassign"]:
        rows = []
        for facts, query, target in group:
            first, second, third = facts.splitlines(keepends=True)
            rows.append((first + second, third + query, target))
        delayed.append(rows)
    results["delayed_overwrite"] = {
        str(n): measure(net, alpha, delayed, before=2, after=n) for n in (1, 2, 4)
    }
    results["auto_delayed"] = automatic(net, alpha, stopper, delayed, True)
    results["auto_early"] = automatic(net, alpha, stopper, sets["ask_3"], True)
    print(
        path.stem,
        {k: (v["hits"], round(v["mean_steps_first"], 2)) for k, v in results.items() if "hits" in v},
        "delayed overwrite",
        [r["hits"] for r in results["delayed_overwrite"].values()],
        flush=True,
    )
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    (dest / (path.stem + ".auto.json")).write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    torch.set_num_threads(1)
    for path in p.parse_args().paths:
        run(path)
