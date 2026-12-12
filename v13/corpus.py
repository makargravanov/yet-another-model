import json
import random
import string
from pathlib import Path

import torch


class Alphabet:
    def __init__(self, chars):
        self.chars = chars
        self.ids = {c: i for i, c in enumerate(chars)}
        self.size = len(chars)

    @classmethod
    def from_train(cls, train):
        chars = set("ЁЙЪЫ" + string.ascii_letters + string.digits + string.punctuation + " \n\t")
        for text in train:
            chars.update(text)
        return cls("�" + "".join(sorted(chars - {"�"})))

    def encode(self, text):
        return [self.ids.get(c, 0) for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def books(split):
    items = json.loads(Path("books.json").read_text())
    return {
        item["name"]: (Path("data") / (Path(item["file"]).stem + ".txt")).read_text(encoding="utf-8")
        for item in items
        if item["split"] == split
    }


class Sampler:
    def __init__(self, alphabet, train, seed):
        self.rng = random.Random(seed)
        self.data = [torch.tensor(alphabet.encode(text)) for text in train]
        self.sizes = [len(t) for t in self.data]

    def sample(self, batch, length):
        selected = self.rng.choices(self.data, weights=self.sizes, k=batch)
        return torch.stack(
            [t[i : i + length + 1] for t in selected for i in [self.rng.randrange(len(t) - length)]]
        )
