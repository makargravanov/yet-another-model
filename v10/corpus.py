"""Small reproducible Russian ↔ Python corpus. No AST or labels enter either network."""

import hashlib
import itertools
import random
import re
from dataclasses import dataclass

FUNCS = [
    "solve",
    "calc",
    "change",
    "apply",
    "process",
    "update",
    "convert",
    "compute",
    "test_fn",
    "edit",
]
ARGS = ["x", "y", "z", "a", "b", "n", "v", "k", "value", "num"]
OPS = [
    ("возьми модуль", "abs({})"),
    ("прибавь три", "({} + 3)"),
    ("удвой", "({} * 2)"),
    ("вычти два", "({} - 2)"),
    ("возведи в квадрат", "({} ** 2)"),
    ("раздели на два нацело", "({} // 2)"),
    ("смени знак", "(-{})"),
]
STYLES = ("Напиши функцию", "Реализуй функцию", "Создай функцию")
MODES = ("write", "describe", "print")


@dataclass(frozen=True)
class Example:
    first: str
    late: str
    answer: str

    def as_dict(self):
        return {"first": self.first, "late": self.late, "answer": self.answer}


def partition(key):
    # Split the underlying function before choosing prompt wording or translation direction.
    x = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "big") % 100
    return "train" if x < 76 else "dev" if x < 86 else "test"


def unseen_pair(ops):
    return any(b == (a + 1) % len(OPS) for a, b in itertools.pairwise(ops))


def function(name, arg, ops):
    expr = arg
    for op in ops:
        expr = OPS[op][1].format(expr)
    return f"def {name}({arg}):\n    return {expr}"


def translation(rng, mode, split, kind):
    while True:
        length = 4 if kind == "long" else rng.choice([2, 3])
        ops = [rng.randrange(len(OPS)) for _ in range(length)]
        if unseen_pair(ops) != (kind == "pair"):
            continue
        name, arg = rng.choice(FUNCS), rng.choice(ARGS)
        code = function(name, arg, ops)
        if partition(code) == split:
            break
    steps = ", затем ".join(OPS[i][0] for i in ops) + "."
    if mode == "write":
        return Example(f"{rng.choice(STYLES)} {name}({arg}). Сначала {steps}", "", code)
    return Example("Опиши шаги функции.\n" + code, "", "Сначала " + steps)


def bindings(rng, split, depth):
    # Two independent strands. At each level either assignment order is equally likely.
    while True:
        names = rng.sample(ARGS, 2 * (depth + 1))
        values = rng.sample(range(10), 2)
        lines = [f"{names[i]} = {values[i]}" for i in range(2)]
        for step in range(1, depth + 1):
            order = rng.sample(range(2), 2)
            for i, j in enumerate(order):
                lines.append(f"{names[2 * step + i]} = {names[2 * step - 2 + j]}")
            values = [values[j] for j in order]
        code = "\n".join(lines)
        if partition(code) == split:
            break
    return tuple(
        Example(code, f"Что напечатает print({name})?", str(value))
        for name, value in zip(names[-2:], values)
    )


def train_example(rng, mode):
    if mode == "print":
        return rng.choice(bindings(rng, "train", rng.randrange(3)))
    return translation(rng, mode, "train", "known")


def evaluation(count=256, split="test"):
    assert count % 2 == 0 and split in ("dev", "test")
    rng = random.Random(10254 if split == "test" else 321)
    out = {}
    for mode in MODES[:2]:
        for kind in ("known",) if split == "dev" else ("known", "pair", "long"):
            rows = {}
            while len(rows) < count:
                row = translation(rng, mode, split, kind)
                rows[row.answer if mode == "write" else row.first] = row
            out[mode + "_" + kind] = list(rows.values())
    for depth in range(4 if split == "test" else 3):
        pairs = {}
        while len(pairs) < count // 2:
            pair = bindings(rng, split, depth)
            pairs[pair[0].first] = pair
        out[f"print_{depth}"] = [x for pair in pairs.values() for x in pair]
    return out


class Codec:
    """Lossless word pieces. Unseen pieces use their UTF-8 bytes."""

    PAD, START, END, SEP = range(4)
    OFFSET = 260
    pattern = re.compile(r" {4}| ?\w+| ?\*\*| ?//| ?[^\w\s]|\s")

    def __init__(self, pieces):
        self.pieces = pieces
        self.ids = {s: i + self.OFFSET for i, s in enumerate(pieces)}
        self.size = self.OFFSET + len(pieces)

    @classmethod
    def from_train(cls):
        rng = random.Random(9246)
        pieces = set()
        for _ in range(600):
            ex = train_example(rng, rng.choice(MODES))
            for s in (ex.first, ex.late, ex.answer):
                pieces.update(cls.pattern.findall(s))
        return cls(sorted(pieces))

    def encode(self, text):
        ids = []
        for s in self.pattern.findall(text):
            if s in self.ids:
                ids.append(self.ids[s])
            else:
                ids.extend(4 + b for b in s.encode())
        return ids

    def decode(self, ids):
        data = bytearray()
        for i in ids:
            if i == self.END:
                break
            if i >= self.OFFSET:
                data.extend(self.pieces[i - self.OFFSET].encode())
            elif i >= 4:
                data.append(i - 4)
        return data.decode(errors="replace")
