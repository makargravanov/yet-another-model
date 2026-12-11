"""Verify report provenance against this lab's data and trusted local checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import torch

from architecture.common import fingerprint
from prior.report import checkpoint_dir


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(controls):
    inputs = [Path("benchmark/data", key + ".jsonl") for key in ("train", "val")]
    inputs.append(Path("prior/data/scalars.jsonl"))
    train, val, augmented = [fingerprint(p) for p in inputs]
    wording = Path("prior/oov.json")
    for group, digest in read(wording)["hashes"].items():
        if digest != fingerprint(Path("benchmark/wording-data/cache", group + ".jsonl")):
            raise ValueError(f"{group}: wording hash mismatch")
    reports = {"validation": Path("prior/runs"), "scalars": Path("prior/runs/scalars"),
               "strong": Path("prior/runs/strong"),
               "strong-scalars": Path("prior/runs/strong-scalars")}
    fingerprints = {str(wording): fingerprint(wording)}
    checkpoints = {}
    vocabulary = None
    for name, root in reports.items():
        path = Path("prior", name + ".json")
        report = read(path)
        fingerprints[str(path)] = fingerprint(path)
        expected = {"train": train, "val": val}
        scalar_study = name in ("scalars", "strong-scalars")
        if scalar_study:
            expected.update(train=augmented, vocab_train=train)
        if report["config"]["fingerprints"] != expected:
            raise ValueError(f"{name}: mismatching input data")
        for run in report["runs"]:
            model, mode, seed = [run[k] for k in ("model", "mode", "seed")]
            folder = checkpoint_dir(root, model, mode, seed, None if scalar_study else controls)
            key = f"{name}/{model}-{mode}-{seed}"
            last = folder / "last.pt"
            saved = torch.load(last, weights_only=True, map_location="cpu")
            conf, meta = saved["config"], saved["meta"]
            summary = run["scores"][-1]
            if (conf["fingerprints"] != expected or conf["params"] != run["params"]
                    or (conf["model"], conf["init"], conf["seed"]) != (model, mode, seed)
                    or meta["step"] != summary["step"] or meta["step"] != 1200
                    or meta["target_tokens"] != summary["train_tokens"]
                    or meta["train_cpu_sec"] != summary["train_cpu_s"]):
                raise ValueError(f"{key}: checkpoint mismatch")
            if vocabulary is None:
                vocabulary = saved["tokens"]
            if saved["tokens"] != vocabulary:
                raise ValueError(f"{key}: vocabulary mismatch")
            checkpoints[key] = fingerprint(last)
    scripts = sorted(Path("prior").glob("*.py")) + [Path("prior/run.sh")]
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "inputs_sha256": {str(p): fingerprint(p) for p in inputs},
            "reports_sha256": fingerprints,
            "scripts_sha256": {str(p): fingerprint(p) for p in scripts},
            "shared_vocabulary_size": len(vocabulary),
            "shared_vocabulary_sha256": hashlib.sha256(json.dumps(vocabulary).encode()).hexdigest(),
            "local_last_checkpoint_sha256": checkpoints}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, help="Reuse pilots and stronger baselines here")
    args = parser.parse_args()
    manifest = verify(args.controls)
    Path("prior/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Verified", len(manifest["local_last_checkpoint_sha256"]), "final checkpoints.")
