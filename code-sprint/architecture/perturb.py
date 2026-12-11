"""Optional training-only lexical perturbations; never touch solutions or cases."""
import random

import torch

from .lex import BYTE_START


class SourceVariations:
    def __init__(self, vocab, seed, move_header=0.0, byte_rate=0.0):
        if not (0 <= move_header <= 1 and 0 <= byte_rate <= 1):
            raise ValueError("Perturbation probabilities must be in [0,1]")
        # Independent RNGs: toggling a perturbation doesn't affect batch order,
        # model initialization, dropout, or the choice of moved rows.
        self.move_rng = random.Random(seed + 1627)
        self.byte_rng = random.Random(seed + 1093)
        self.move_header = move_header
        self.byte_rate = byte_rate
        self.period = vocab.ids.get(".")
        self.colon = vocab.ids.get(":")
        self.space = vocab.ids.get(" ")
        self.open = vocab.ids.get("(")
        self.close = vocab.ids.get(")")
        self.spellings = {
            i: [BYTE_START + b for b in text.encode("utf-8")]
            for i, text in enumerate(vocab.tokens)
            if text and len(text) > 1 and text.isalpha()
        }
        self.moved = 0
        self.decomposed = 0

    def _move(self, tokens):
        if None in (self.space, self.period, self.open, self.close):
            return tokens
        end = next((i for i, value in enumerate(tokens) if value in (self.period, self.colon)), None)
        if end is None or end + 2 >= len(tokens) or tokens[end + 1] != self.space:
            return tokens
        header = tokens[:end]
        if self.open not in header or self.close not in header:
            return tokens
        self.moved += 1
        return tokens[end + 2:] + [self.space] + header + [self.period]

    def _bytes(self, tokens):
        out = []
        for t in tokens:
            if t in self.spellings and self.byte_rng.random() < self.byte_rate:
                out.extend(self.spellings[t])
                self.decomposed += 1
            else:
                out.append(t)
        return out

    def __call__(self, prompt):
        bos, *tokens, eos = prompt.tolist()
        if self.move_header and self.move_rng.random() < self.move_header:
            tokens = self._move(tokens)
        if self.byte_rate:
            tokens = self._bytes(tokens)
        return torch.tensor([bos, *tokens, eos], dtype=prompt.dtype)
