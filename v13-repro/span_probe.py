"""Evaluate saved span checkpoints on contrasts outside their training generator."""
import argparse
import json
from pathlib import Path
import sys
import torch

from span_probe_data import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("span_followup/runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/span-probe.json"))
    args = parser.parse_args()
    directory = Path(__file__).parent / "span_followup"
    sys.path.insert(0, str(directory))
    from span_exp import generate, load, ALPHABET

    torch.set_num_threads(1)
    results = {}
    for model_name in ("later", "transformer", "span", "timing"):
        for seed in (17, 83):
            key = f"{model_name}-{seed}"
            model, mode = load(args.weights / (key + ".pt"))
            results[key] = evaluate(lambda ps: generate(model, mode, ps), ALPHABET)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
