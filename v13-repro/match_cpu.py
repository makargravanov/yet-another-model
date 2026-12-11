"""Select the latest checkpoint no slower than the Transformer at 750 steps."""
import argparse
import json
from pathlib import Path
import torch
from corpus import BookWindows, Vocabulary, read
from experiment import score
from models import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    books = read(args.corpus)
    result = {}
    for seed in (17, 83):
        reports = {kind: json.loads((args.runs / f"prose-{kind}-{seed}.json").read_text())
                   for kind in ("graph", "transformer", "gru")}
        budget = reports["transformer"]["curve"][-1]["cpu_seconds"]
        result[seed] = {"budget_seconds": budget, "transformer": reports["transformer"]["test"]}
        checkpoint = torch.load(args.runs / f"prose-transformer-{seed}.pt", weights_only=True)
        vocab = Vocabulary([])
        vocab.chars = checkpoint["vocab"]
        vocab.ids = {c: i for i, c in enumerate(vocab.chars)}
        for kind in ("graph", "gru"):
            candidates = [p for p in reports[kind]["curve"] if p["cpu_seconds"] <= budget and p["step"] > 1]
            if not candidates:
                raise RuntimeError(f"No {kind} checkpoint fits {budget} seconds")
            last = candidates[-1]
            model = build(kind, len(vocab.chars))
            model.load_state_dict(torch.load(args.runs / f"prose-{kind}-{seed}-step{last['step']}.pt",
                                              weights_only=True))
            result[seed][kind] = {
                "step": last["step"], "cpu_seconds": last["cpu_seconds"],
                "test": {book[0]: score(model, kind, BookWindows([book], vocab)) for book in books["test"]},
            }
    (args.runs / "matched-cpu.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
