"""Generate supervised text examples. Only training and scoring use the reference paths."""

import random
import string
from dataclasses import dataclass

from base import partition

NAMES = tuple(string.ascii_lowercase) + ("num", "value")
QUERIES = ("Что напечатает print({})?", "Чему равно {}?", "Выведи значение {}.")
TRAIN_DEPTH = 4


@dataclass(frozen=True)
class Case:
    source: str
    question: str
    path: tuple[str, ...]  # queried name, zero or more intermediate names, final digit

    @property
    def answer(self):
        return self.path[-1]


def examples(rng, roots, depth, split, branch=False):
    """Two independent strands, plus distractors. Build the examples before asking anything."""
    assert roots >= 2 and roots + 2 * depth <= len(NAMES)
    while True:
        names = rng.sample(NAMES, roots + 2 * depth)
        digits = rng.sample(string.digits, min(roots, 10)) + rng.choices(
            string.digits, k=max(roots - 10, 0)
        )
        paths = {name: (name, digit) for name, digit in zip(names, digits)}
        strands = [[names[0]], [names[1]]] + [[name] for name in names[2:roots]]
        for layer in range(depth):
            for i in range(2):
                previous = strands[i][-1]
                name = names[roots + layer * 2 + i]
                paths[name] = (name, *paths[previous])
                strands[i].append(name)
        # Interleave chains while preserving Python's use-after-definition ordering.
        remaining = [row.copy() for row in strands]
        order = []
        while remaining:
            strand = rng.choice(remaining)
            order.append(strand.pop(0))
            if not strand:
                remaining.remove(strand)
        source = "\n".join(f"{name} = {paths[name][1]}" for name in order)
        if partition(source) == split:
            break
    if branch:
        return [Case(source, QUERIES[0].format(name), paths[name]) for name in order]
    q = rng.choice(QUERIES) if split == "train" else QUERIES[0]
    return [Case(source, q.format(s[-1]), paths[s[-1]]) for s in strands[:2]]


def train_case(rng):
    roots = rng.randint(2, 8)
    depth = rng.randint(0, TRAIN_DEPTH)
    # Sometimes ask about a shorter path within a long program.
    return rng.choice(examples(rng, roots, depth, "train", branch=rng.random() < 0.25))


def test_pairs(depth, roots=6, n=128, split="test"):
    rng = random.Random((301 if split == "test" else 751) + 1000 * depth + 100000 * roots)
    result = {}
    while len(result) < n:
        pair = examples(rng, roots, depth, split)
        result[pair[0].source] = pair
    return list(result.values())


def memory_ids(codec, text):
    # The same token has the same address with and without a preceding space.
    return [idx for piece in codec.pattern.findall(text) for idx in codec.encode(piece.strip(" \t"))]
