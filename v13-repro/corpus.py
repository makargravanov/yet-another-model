"""Disjoint works from RusLit, normalised identically for all models."""
import re
import hashlib
import unicodedata
from pathlib import Path
import torch

WORKS = {
    "train": ("Анна Каренина", "Воскресение", "Детство", "Отрочество", "Юность",
              "Два гусара", "Крейцерова соната", "Семейное счастье"),
    "val": ("Казаки",),
    "test": ("Хаджи-Мурат", "Смерть Ивана Ильича"),
}


def read(root):
    corpus = {}
    seen = set()
    for split, names in WORKS.items():
        corpus[split] = []
        for name in names:
            text = (Path(root) / (name + ".txt")).read_text(encoding="utf-8-sig")
            text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
            fingerprint = hashlib.sha256(text.encode()).hexdigest()
            if fingerprint in seen or len(text) < 10_000:
                raise ValueError(f"duplicate or too short: {name}")
            seen.add(fingerprint)
            corpus[split].append((name, text, fingerprint))
    return corpus


class Vocabulary:
    def __init__(self, texts, extra=""):
        self.chars = ["\0", "\ufffd"] + sorted(set("".join(texts) + extra) - {"\0", "\ufffd"})
        self.ids = {c: i for i, c in enumerate(self.chars)}

    def encode(self, text):
        return torch.tensor([self.ids.get(c, 1) for c in text], dtype=torch.long)

    def decode(self, tokens):
        return "".join(self.chars[t] for t in tokens)


class BookWindows:
    def __init__(self, books, vocab, length=128):
        self.length = length
        encoded = [vocab.encode(text) for _, text, _ in books]
        self.data = torch.cat(encoded)
        # One valid-start index per position; never cross work boundaries.
        self.starts = torch.cat([torch.arange(offset, offset + len(book) - length)
                                 for offset, book in zip(self._offsets(encoded), encoded)])
        self.positions = torch.arange(length + 1)

    @staticmethod
    def _offsets(books):
        offset = 0
        for book in books:
            yield offset
            offset += len(book)

    def batch(self, rng, batch):
        starts = self.starts[torch.randint(len(self.starts), (batch,), generator=rng)]
        return self.data[starts[:, None] + self.positions]
