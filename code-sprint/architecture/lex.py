"""Lossless training-only lexer. No Python parser, operation labels or answer grammar."""
from collections import Counter
import hashlib
import keyword
import random
import re

PAD, BOS, EOS = range(3)
BYTE_START = 3
LEX_START = BYTE_START + 256
LEXEME = re.compile(
    r"[A-Za-z_][A-Za-z_0-9]*|[0-9]| +|\t+|\*\*|//|==|!=|<=|>=|->|\+=|-=|[\s\S]"
)
GROUPED = re.compile(LEXEME.pattern.replace("[0-9]", "[0-9]+"))
SIGNATURE = re.compile(
    r"^(?:implement|write|define)\s+(?:the\s+python\s+function\s+)?solve"
    r"\(([a-zA-Z_0-9, \t]*)\)", re.IGNORECASE
)
IDENT = re.compile(r"[a-zA-Z_]\w*\Z", re.ASCII)


def formals(prompt):
    match = SIGNATURE.match(prompt)
    if not match or not match[1].strip():
        return (), 0
    names = tuple(s.strip() for s in match[1].split(","))
    if any(not IDENT.fullmatch(s) or keyword.iskeyword(s) or s == "solve" for s in names):
        return (), 0
    if len(set(names)) != len(names):
        return (), 0
    return names, match.end()


class Vocabulary:
    def __init__(self, tokens, symbols=0, arg_slots=0, arg_control=False):
        self.tokens = tokens
        self.symbols = symbols
        self.arg_slots = arg_slots
        self.arg_control = arg_control
        self.ids = {part: i for i, part in enumerate(tokens) if part is not None}

    @classmethod
    def fit(cls, texts, max_tokens=1024, min_count=2, symbols=0, arg_slots=0, arg_control=False):
        """One token per frequent lexeme, one per digit, UTF-8 bytes otherwise."""
        reserve = symbols + arg_slots
        if symbols < 0 or arg_slots < 0 or max_tokens < LEX_START + reserve:
            raise ValueError(f"Reserve {LEX_START} tokens for byte fallback and valid slot counts")
        counts = Counter()
        for text in texts:
            counts.update(LEXEME.findall(text))
        limit = max_tokens - LEX_START - reserve
        lexemes = [s for s, n in counts.most_common(limit) if n >= min_count]
        return cls([None] * LEX_START + lexemes + [None] * reserve, symbols, arg_slots, arg_control)

    def bindings(self, prompt):
        """Bind exact numerals and optional public formal argument names.

        Numeric IDs are deterministically shuffled by prompt; argument IDs
        follow declaration order. Nothing is fitted on outputs or cases.
        """
        first_arg = len(self.tokens) - self.arg_slots
        mapping = {}
        if self.symbols:
            seed = hashlib.sha256(prompt.encode("utf-8")).digest()
            slots = list(range(first_arg - self.symbols, first_arg))
            random.Random(seed).shuffle(slots)
            numerals = dict.fromkeys(part for part in GROUPED.findall(prompt)
                                     if part.isascii() and part.isdigit())
            mapping.update(zip(numerals, slots))
        if self.arg_slots and not self.arg_control:
            names, _ = formals(prompt)
            mapping.update(zip(names, range(first_arg, len(self.tokens))))
        return mapping

    def encode_source(self, prompt, bindings):
        """Keep prose intact when a parameter (like 'a') is also a word."""
        if not self.arg_slots or self.arg_control or not bindings:
            return self.encode(prompt, bindings)
        _, end = formals(prompt)
        if not end:
            return self.encode(prompt, bindings)
        number_bindings = {text: tok for text,tok in bindings.items()
                           if tok < len(self.tokens) - self.arg_slots}
        return self.encode(prompt[:end], bindings) + self.encode(prompt[end:], number_bindings)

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
                result.extend(self.literal_units(part))
        return result

    def literal_units(self, part):
        return [BYTE_START + val for val in part.encode("utf-8")]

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
