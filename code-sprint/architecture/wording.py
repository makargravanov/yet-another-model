"""Score frozen checkpoints on five matched validation phrasings only."""
import argparse
import json
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint
from architecture.generate import generate, load
from benchmark.evaluate import individual, metrics, read_jsonl
from benchmark.wording import DEFAULT_OUT, VARIANTS


def variants(root):
    data = {}
    for stem in VARIANTS:
        tasks = read_jsonl(root / (stem + ".jsonl"))
        if any(row.get("split") != "val" for row in tasks.values()):
            raise ValueError(f"{stem}: validation prompts only")
        data[stem] = tasks
    familiar = data["familiar"]
    for stem, tasks in data.items():
        if tasks.keys() != familiar.keys():
            raise ValueError(f"{stem}: unmatched IDs")
        if any(row["cases"] != familiar[key]["cases"] for key, row in tasks.items()):
            raise ValueError(f"{stem}: case mismatch")
    return data


def assess(run, prompts):
    checkpoint = run / "last.pt"
    model, vocab, meta = load(checkpoint)
    if vocab.symbols:
        raise ValueError("Use unslotted runs: rewording can alter per-prompt slot IDs")
    scores, reports = {}, {}
    for name, tasks in prompts.items():
        inputs = [dict(id=r["id"], prompt=r["prompt"]) for r in tasks.values()]
        predictions, stats = generate(model, vocab, inputs)
        path = run / f"wording-{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in predictions), encoding="utf-8")
        details = list(individual(tasks, {r["id"]: r for r in predictions}))
        scores[name] = {r["id"] for r in details if r["passed"]}
        reports[name] = {**metrics(details), **stats}
    for name, report in reports.items():
        report["won_vs_familiar"] = len(scores[name] - scores["familiar"])
        report["lost_vs_familiar"] = len(scores["familiar"] - scores[name])
    result = dict(checkpoint_sha256=fingerprint(checkpoint), step=meta["step"], variants=reports)
    (run / "wording.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(run.name, {name: report["passed"] for name, report in reports.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = variants(args.prompts)
    for run in args.runs:
        assess(run, data)


if __name__ == "__main__":
    main()
