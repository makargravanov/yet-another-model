"""Lossless train-only lexer. No Python parser, operation labels or answer grammar."""
import re
from collections import Counter

PAD, BOS, EOS = range(3)
BYTE_START = 3
LEX_START = BYTE_START + 256
LEXEME = re.compile(
    r"[A-Za-z_][A-Za-z_0-9]*|[0-9]| +|\t+|\*\*|//|==|!=|<=|>=|->|\+=|-=|[\s\S]"
)


class Vocabulary:
    def __init__(self, tokens):
        self.tokens = tokens
        self.ids = {part: i for i, part in enumerate(tokens) if part is not None}

    @classmethod
    def fit(cls, texts, max_tokens=1024, min_count=2):
        """One token per frequent lexeme, one per digit, UTF-8 bytes otherwise."""
        if max_tokens < LEX_START:
            raise ValueError(f"max_tokens must be >= {LEX_START} for byte fallback")
        counts = Counter()
        for text in texts:
            counts.update(LEXEME.findall(text))
        lexemes = [s for s, n in counts.most_common(max_tokens - LEX_START) if n >= min_count]
        return cls([None] * LEX_START + lexemes)

    def encode(self, text):
        result = []
        for part in LEXEME.findall(text):
            token = self.ids.get(part)
            if token is not None:
                result.append(token)
            else:
                result.extend(BYTE_START + val for val in part.encode("utf-8"))
        return result

    def decode(self, ids):
        data = bytearray()
        for i in ids:
            if i == EOS:
                break
            if i >= LEX_START:
                data.extend(self.tokens[i].encode("utf-8"))
            elif i >= BYTE_START:
                data.append(i - BYTE_START)
        return data.decode("utf-8", errors="replace")
