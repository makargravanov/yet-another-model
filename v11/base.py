"""Re-use v10 components without modifying its code."""

import sys
from pathlib import Path

V10 = Path(__file__).resolve().parents[1] / "v10"
sys.path.insert(0, str(V10))

from corpus import Codec, evaluation, partition
from model import MAX_POS, D, RecurrentModel
from probe import programs
from run import load as v10_load

__all__ = [
    "MAX_POS",
    "V10",
    "Codec",
    "D",
    "RecurrentModel",
    "evaluation",
    "partition",
    "programs",
    "v10_load",
]
