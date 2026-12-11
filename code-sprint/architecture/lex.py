"""Lossless training-only lexer. No Python parser, operation labels or answer grammar."""
from collections import Counter
import hashlib
import random
import re

PAD, BOS, EOS = range(3)
BYTE_START = 3
LEX_START = BYTE_START + 256
LEXEME = re.compile(
    r"[A-Za-z_][A-Za-z_0-9]*|[0-9]| +|\t+|\*\*|//|==|!=|<=|>=|->|\+=|-=|[\s\S]"
)
GROUPED = re.compile(LEXEME.pattern.replace("[0-9]", "[0-9]+"))


class Vocabulary:
    def __init__(self, tokens, symbols=0):
        self.tokens = tokens
        self.symbols = symbols
        self.ids = {part: i for i, part in enumerate(tokens) if part is not None}

    @classmethod
    def fit(cls, texts, max_tokens=1024, min_count=2, symbols=0):
        """One token per frequent lexeme, one per digit, UTF-8 bytes otherwise."""
        if symbols < 0 or max_tokens < LEX_START + symbols:
            raise ValueError(f"Reserve {LEX_START} tokens for byte fallback plus >=0 symbol slots")
        counts = Counter()
        for text in texts:
            counts.update(LEXEME.findall(text))
        limit = max_tokens - LEX_START - symbols
        lexemes = [s for s, n in counts.most_common(limit) if n >= min_count]
        return cls([None] * LEX_START + lexemes + [None] * symbols, symbols)

    def bindings(self, prompt):
        """Optional prompt-only slots for exact integer spellings.

        Permute IDs deterministically per source so late slots are trainable
        even on short sequences. Repeated occurrences share one ID. Neither
        the solution nor any hidden metadata is used to construct the map.
        """
        if not self.symbols:
            return {}
        seed = hashlib.sha256(prompt.encode("utf-8")).digest()
        slots = list(range(len(self.tokens) - self.symbols, len(self.tokens)))
        random.Random(seed).shuffle(slots)
        numerals = dict.fromkeys(part for part in GROUPED.findall(prompt) if part.isascii() and part.isdigit())
        return dict(zip(numerals, slots))

    def encode(self, text, bindings=None):
        result = []
        pattern = GROUPED if bindings else LEXEME
        for part in pattern.findall(text):
            if bindings and part in bindings:
                result.append(bindings[part])
            elif part in self.ids:
                result.append(self.ids[part])
            elif bindings and len(part) > 1 and part.isascii() and part.isdigit():
                result.extend(self.encode(part))
            else:
                result.extend(BYTE_START + val for val in part.encode("utf-8"))
        return result

    def decode(self, ids, bindings=None):
        lookup = {slot: val for val, slot in (bindings or {}).items()}
        data = bytearray()
        for i in ids:
            if i == EOS:
                break
            if i >= LEX_START:
                # A hallucinated unbound slot is not silently dropped or repaired.
                part = self.tokens[i] or lookup.get(i, "\ufffd")
                data.extend(part.encode("utf-8"))
            elif i >= BYTE_START:
                data.append(i - BYTE_START)
        return data.decode("utf-8", errors="replace")
