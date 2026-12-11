"""Generate raw text and final answers. No traces or halt targets."""

import random
import string
from dataclasses import dataclass

from common import NAMES, QUERIES, partition


@dataclass(frozen=True)
class Sample:
    source: str
    question: str
    answer: str


def draw(rng, split="train", *, roots=None, updates=None, novel=False):
    while True:
        n = roots if roots is not None else rng.randint(2, 7)
        m = updates if updates is not None else rng.randint(0, 4)
        pool = list(NAMES) if not novel else [f"field_{i}_new" for i in range(80)]
        rng.shuffle(pool)
        digits = rng.sample(string.digits, min(n, 10)) + rng.choices(string.digits, k=max(n - 10, 0))
        values = {}
        lines = []
        for digit in digits:
            name = pool.pop()
            values[name] = digit
            lines.append(f"{name} = {digit}")
        for _ in range(m):
            copy = rng.random() < 0.72
            old = rng.choice(list(values))
            name = rng.choice(list(values)) if rng.random() < 0.55 else pool.pop()
            rhs = old if copy else rng.choice(string.digits)
            lines.append(f"{name} = {rhs}")
            values[name] = values.get(rhs, rhs)
        src = "\n".join(lines)
        if partition(src) == split:
            break
    return [Sample(src, rng.choice(QUERIES).format(k), v) for k, v in values.items()]


def dev():
    rng = random.Random(741)
    return [rng.choice(draw(rng, "dev")) for _ in range(128)]
