"""Use the v10 frozen text model and the v11 held-out sets."""

import sys
from pathlib import Path

V11 = Path(__file__).resolve().parents[1] / "v11"
sys.path.insert(0, str(V11))

from base import V10, Codec, D, RecurrentModel, partition, v10_load
from stress import rename, rewrite, switch
from tasks import NAMES, QUERIES, Case, examples, test_pairs

__all__ = [
    "NAMES",
    "QUERIES",
    "V10",
    "Case",
    "Codec",
    "D",
    "RecurrentModel",
    "examples",
    "partition",
    "rename",
    "rewrite",
    "switch",
    "test_pairs",
    "v10_load",
]
