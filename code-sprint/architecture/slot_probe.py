"""Measure validation robustness to a fixed relabeling of local numeral slots."""
import argparse
import json
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import fingerprint
from architecture.generate import generate, load
from architecture.lex import Vocabulary
from architecture.mixed_report import describe_run, settings
from benchmark.evaluate import individual, read_jsonl


class ShiftSlots(Vocabulary):
    """Shift all bound IDs by one (mod slot count); visible spellings stay the same."""

    def bindings(self, prompt):
        original = super().bindings(prompt)
        if self.symbols < 2:
            raise ValueError("This intervention needs at least two slots")
        start = len(self.tokens) - self.symbols
        return {word: start + (i - start + 1) % self.symbols for word, i in original.items()}


def totals(records):
    return dict(n=len(records), original=sum(r["original"] for r in records),
                shifted=sum(r["shifted"] for r in records),
                gained=sum(r["shifted"] and not r["original"] for r in records),
                lost=sum(r["original"] and not r["shifted"] for r in records),
                identical=sum(r["identical"] for r in records),
                identical_pass=sum(r["identical"] and r["original"] for r in records))


def probe(run, tasks, cache):
    model, vocab, meta = load(run / "last.pt")
    if getattr(vocab, "arg_slots", 0):
        raise ValueError("This numeric-slot diagnostic does not support argument aliases")
    config = settings(run)
    report, details = describe_run(run, tasks)
    source = read_jsonl(run / "val.jsonl")
    gen = json.loads((run / "val.jsonl.metrics.json").read_text())
    if (meta["step"] != config["steps"] or config["symbols"] != vocab.symbols
            or gen["checkpoint_sha256"] != fingerprint(run / "last.pt")
            or gen["batch"] != 48 or gen["max_new_tokens"] != 192):
        raise ValueError("Mismatched final-checkpoint conditions")
    altered = ShiftSlots(vocab.tokens, vocab.symbols)
    prompts = [dict(id=d["id"], prompt=d["prompt"]) for d in tasks.values()]
    shifted, _ = generate(model, altered, prompts)
    predictions = {r["id"]: r for r in shifted}
    rows = []
    for score in individual(tasks, predictions):
        uid = score["id"]
        code = predictions[uid]["code"]
        rows.append(dict(id=uid, changed=bool(vocab.bindings(tasks[uid]["prompt"])),
                         original=details[uid]["passed"], shifted=score["passed"],
                         identical=code == source[uid]["code"], status=score["status"], code=code))
    path = cache / f"{run.name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return dict(model=report["model"], seed=config["seed"], step=meta["step"], symbols=vocab.symbols,
                records_sha256=fingerprint(path), all=totals(rows),
                has_slots=totals([r for r in rows if r["changed"]]),
                without_repair=totals([r for r in rows if tasks[r["id"]]["suite"] != "repair"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(__file__).parent / "runs" / "slot-probe")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    tasks = read_jsonl(args.val)
    if any(row.get("split") != "val" for row in tasks.values()):
        raise ValueError("Only validation tasks are supported")
    summary = dict(split="mixed validation, not test", val_sha256=fingerprint(args.val),
                   intervention="All numeral slot IDs +1 modulo slot count at inference", runs={})
    for run in args.runs:
        if settings(run)["fingerprints"]["val"] != summary["val_sha256"]:
            raise ValueError(f"{run}: different validation split")
        result = probe(run, tasks, args.cache)
        summary["runs"][run.name] = result
        print(run.name, result["all"], flush=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
