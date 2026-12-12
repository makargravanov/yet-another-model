"""Recenter a frozen stencil only for a unique, explicit public declaration."""
from collections import Counter
import keyword
import re
from statistics import median_low

import torch

CALL = re.compile(r"\bsolve\s*\(")
DECLARATION = re.compile(
    r"(?i:\b(?:write|implement|define)\s+(?:the\s+(?:python\s+)?function\s+)?)"
    r"solve\(([A-Za-z_][A-Za-z_0-9]*(?:, *[A-Za-z_][A-Za-z_0-9]*)*)?\)"
)


def name_index(prompt, token_ids, solve_id):
    """Return one observed position, or abstain on any ambiguity."""
    if solve_id is None or len(CALL.findall(prompt)) != 1:
        return None
    match = DECLARATION.search(prompt)
    if not match:
        return None
    names = [name.strip() for name in match[1].split(",")] if match[1] else []
    if len(set(names)) != len(names) or any(keyword.iskeyword(n) or n == "solve" for n in names):
        return None
    positions = [i for i, t in enumerate(token_ids) if t == solve_id]
    return positions[0] if len(positions) == 1 else None


def calibrate(vocab, prompts):
    """Training input text only. Position 0 is BOS."""
    histogram = Counter()
    for prompt in prompts:
        source = vocab.encode_source(prompt, vocab.bindings(prompt))
        index = name_index(prompt, source, vocab.ids.get("solve"))
        if index is not None:
            histogram[1 + index] += 1
    if not histogram:
        raise ValueError("No unambiguous declarations in training prompts")
    return median_low(histogram.elements()), dict(histogram)


def displacement(vocab, prompt, source_ids, center):
    seen = name_index(prompt, source_ids, vocab.ids.get("solve"))
    return None if seen is None else max(seen - center, 0)


class Anchored:
    """An inference-only wrapper; neither a text stripper nor token reranker."""

    def __init__(self, base, excess):
        self.base = base
        self.excess = torch.as_tensor(excess, dtype=torch.long)
        self.decode = base.decode

    def encode(self, prompts):
        tape = self.base.encode(prompts)
        address = tape[-1]
        indices = self.excess.to(address.device).view(-1, 1, 1)
        if indices.size(0) != address.size(0):
            raise ValueError("Missing or extra signature offsets")
        offset = address.gather(-1, indices) - address[..., :1]
        return (*tape[:-1], address - offset)

