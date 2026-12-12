"""Synthetic paired questions. Only the optional guided loss uses the span annotations."""

import random
import string
from dataclasses import dataclass

import objects  # noqa: F401 - register the v13-v16 packages

# isort: split
from dataset import chain
from mixed import NAMES

LETTERS = string.ascii_lowercase
GIVEN = [
    "Анны",
    "Марины",
    "Фёдора",
    "Ивана",
    "Ирины",
    "Никиты",
    "Ольги",
    "Андрея",
    "Алисы",
    "Аллы",
    "Сони",
    "Олега",
]
LAST = ["Беловой", "Петровой", "Котовой", "Зиминой", "Смирновой", "Романовой", "Орловой", "Волковой"]
FEMALE = ["Анны", "Марины", "Ирины", "Ольги", "Алисы", "Аллы", "Сони"]


@dataclass
class Example:
    text: str
    answer: str
    labels: list


def render(lines, query, answer, sep=" = ", natural=False):
    """Produce raw text and optional take / key / allocate / query targets."""
    labels = []
    words = []

    def add(chunk, inside=False, role=0):
        words.append(chunk)
        for i in range(len(chunk)):
            labels.append(
                [
                    int(inside),
                    int(i == 0 and role == 1),
                    int(i == 0 and role == 2),
                    int(i == 0 and role == 3),
                ]
            )

    for name, value in lines:
        if natural:
            add("Код ")
        add(name, True)
        add((": как у " if not value.isdigit() else ": ") if natural else sep, role=1)
        add(value, True)
        add(".\n" if natural else "\n", role=2)
    add("Какой код у " if natural else "print(")
    add(query, True)
    add("?\n" if natural else ")\n", role=3)
    return Example("".join(words), answer + "\n", labels)


def names(rng, kind):
    if kind == "short":
        return list(NAMES)
    if kind == "people":
        return rng.sample(GIVEN, len(NAMES))
    if kind == "full":
        return rng.sample([a + " " + b for a in FEMALE for b in LAST], len(NAMES))

    def word(n):
        return "".join(rng.choices(LETTERS, k=n))

    if kind in ("prefix", "suffix", "middle"):
        common = word(rng.randint(1, 4))
        affix = "_" + word(2)
        return [
            (common + "_" if kind != "suffix" else "") + c + (affix if kind != "prefix" else "")
            for c in rng.sample(LETTERS, 8)
        ]
    if kind == "long":
        return [word(rng.randint(2, 6)) + c for c in rng.sample(LETTERS, 8)]
    raise ValueError(kind)


def pairs(rng, depth, kind, sep=" = ", overwrite=False, part="train"):
    level = depth if rng.random() < 0.8 else rng.randrange(depth + 1)
    group = chain(rng, depth, part, level)
    mapping = dict(zip(NAMES, names(rng, kind), strict=True))
    lines = [
        (mapping[a], mapping.get(v, v))
        for a, v in (line.split(" = ") for line in group[0][0].splitlines())
    ]
    qa = [(mapping[q[6]], a[0]) for _, q, a in group]
    if overwrite:
        # Change a source after its value was copied. Both questions use this one program.
        a, b = lines[:2]
        saved = next(n for n, v in lines if v == a[0])
        lines.append((a[0], b[1]))
        qa = [(a[0], b[1]), (saved, a[1])]
    return [render(lines, q, v, sep, kind in ("people", "full")) for q, v in qa]


def batches(seed, steps, size=10, rich=True):
    rng = random.Random(27419 + seed)
    for i in range(steps):
        depth = rng.randrange(1 + (0 if i < 75 else 1 if i < 170 else 2))
        kind = rng.choice(
            ["short"] * 4
            + (
                ["long", "prefix", "suffix", "middle"] * 2 + ["people", "full"] * 2
                if rich and i >= 35
                else []
            )
        )
        sep = " = "
        if rng.random() < 0.42:
            sep = " " * rng.randrange(3) + "=" + " " * rng.randrange(3)
        overwrite = rich and depth > 0 and rng.random() < 0.22
        yield [row for _ in range(size) for row in pairs(rng, depth, kind, sep, overwrite)]
