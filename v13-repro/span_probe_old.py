"""Run word-memory controls on the independent span probes."""
import importlib.util
import json
from pathlib import Path
import sys
import torch

from span_probe_data import evaluate


def main():
    directory = Path(__file__).parent / "memory_followup"
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("old_free", directory / "check_free.py")
    old_free = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_free)
    torch.set_num_threads(1)
    metrics = {}
    for seed in (17, 83):
        for kind in ("later", "transformer"):
            key = f"{kind}-{seed}"
            model, mode = old_free.load(directory / "runs" / (key + ".pt"))
            metrics[key] = evaluate(lambda ps: old_free.generate(model, mode, ps), old_free.CHARS)
    destination = Path(__file__).parent / "runs" / "span-probe-old.json"
    destination.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
