"""Fetch the original (not sanitized) official MBPP release and notices, never execute it."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .natural_fetch import get

SOURCE_REV = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
CARD_REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
GOOGLE = f"https://raw.githubusercontent.com/google-research/google-research/{SOURCE_REV}"
CARD = f"https://huggingface.co/datasets/google-research-datasets/mbpp/raw/{CARD_REV}/README.md"
CC_BY = "https://creativecommons.org/licenses/by/4.0/legalcode.txt"
CACHE = Path(__file__).with_name("cache") / "mbpp"
FILES = {
    "mbpp.jsonl": (f"{GOOGLE}/mbpp/mbpp.jsonl", "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"),
    "UPSTREAM.md": (f"{GOOGLE}/mbpp/README.md", "02d63a4ffdad806c3c87b5ea2aa91e946f6eec0c2869643b09831650883f41be"),
    "DATASET_CARD.md": (CARD, "6377d5c76ba46b9e650daa6d5eb592e671c9b15586e39f23f50ed9bf2ac54cf6"),
    "GOOGLE-LICENSE": (f"{GOOGLE}/LICENSE", "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    "CC-BY-4.0.txt": (CC_BY, "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"),
}
ATTRIBUTION = f"""Mostly Basic Python Problems (MBPP), Austin et al., 2021.
Released with Program Synthesis with Large Language Models.
Source: {GOOGLE}/mbpp/mbpp.jsonl
Paper: https://arxiv.org/abs/2108.07732
Dataset card: {CARD}
Dataset license: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
Upstream repository notice: see source/GOOGLE-LICENSE.
Changes: small compatibility-filtered subsets, standardized entry name and
prompt, removed docstrings and source formatting, assertions converted to
literal cases. The original source and notices are under source/.
The dataset authors have not endorsed this adaptation.
"""


def retrieve(cache=CACHE, offline=False):
    base = cache / "source"
    base.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in FILES.items():
        path = base / name
        if not path.exists() and offline:
            raise FileNotFoundError(path)
        raw = path.read_bytes() if path.exists() else get(url, 750_000)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Pin mismatch: {name}")
        if not path.exists():
            path.write_bytes(raw)
    if "cc-by-4.0" not in (base / "DATASET_CARD.md").read_text().lower():
        raise ValueError("Unexpected MBPP card license")
    (cache / "ATTRIBUTION.txt").write_text(ATTRIBUTION, encoding="utf-8")
    return base / "mbpp.jsonl"
