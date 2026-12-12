"""Isolated paired CPU run. Use python -m segment_stencil.run {marked,segmented}."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from architecture import recovery, train
from architecture.common import fingerprint
from .lanes import PLAIN, SPLIT, MarkedVocabulary, build

HOME = Path(__file__).resolve().parent
BASE = Path("broad_mix/cache")
MIX = BASE / "retrieval/mixture/mixed.jsonl"
VOCAB = BASE / "extended-pair/expanded/vocab.jsonl"
VAL = BASE / "retrieval/broad-val.jsonl"
RUNS = Path("segment_stencil/runs")
ARCH_ENGINE = recovery.engine_id
SOURCES = ("lanes.py", "run.py", "PLAN.md")
ARMS = (PLAIN, SPLIT)


def engine_id():
    key = hashlib.sha256(ARCH_ENGINE().encode())
    for name in SOURCES:
        key.update(name.encode())
        key.update((HOME/name).read_bytes())
    return key.hexdigest()


@contextmanager
def isolated():
    # Keep stock modules untouched on disk and restore even on interruption.
    with patch.object(train,"build",build), patch.object(train,"Vocabulary",MarkedVocabulary), \
         patch.object(recovery,"engine_id",engine_id):
        yield


def arguments(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    params = ["paired", "--model", "stencil", "--train", str(MIX), "--vocab-train", str(VOCAB),
              "--val", str(VAL), "--width", "128", "--steps", "1800", "--seed", "17",
              "--batch", "24", "--threads", "1", "--val-every", "300", "--symbols", "8",
              "--arg-slots", "4", "--out", str(RUNS / arm), "--recover"]
    with patch("sys.argv", params):
        opts = train.arguments()
    # Persist a distinctive model ID so standard loaders fail rather than
    # silently treating a segmented checkpoint as a plain Stencil.
    opts.model = arm
    return opts


def check_freeze():
    info = json.loads((HOME / "freeze.json").read_text())
    if info["engine_sha256"] != engine_id():
        raise ValueError("Frozen experiment source changed")
    for path, digest in info["files"].items():
        if fingerprint(path) != digest:
            raise ValueError(f"Frozen input changed: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    arm = parser.parse_args().arm
    check_freeze()
    with isolated():
        train.main(arguments(arm))


if __name__ == "__main__":
    main()

