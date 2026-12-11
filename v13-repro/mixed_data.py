"""Small synthetic reading tests. No parser, execution or task switch at inference.

A split owns unordered key pairs, not individual rows. Swapping the keys,
changing the values or rewording a prompt cannot move a story across splits.
The templates and all individual keys/values are familiar at test time.
"""
from itertools import permutations
import random

_NAMES = "Маша Лена Зина Инна Алла Таня Катя Юлия Нина Рита Вера Поля Даша Соня Галя Женя".split()
_ITEMS = "чай сок сыр рис лук мак суп лак мел шар".split()
_VARS = "abcdefghijklmnop"
_DIGITS = "0123456789"
_SUFFIX = "\nОтвет: "
_ROUNDS = {"train": range(11), "val": range(11, 13), "test": range(13, 15)}


def _pairs(keys, split):
    """Round robin: each of the 16 keys occurs once per round."""
    for r in _ROUNDS[split]:
        yield keys[15], keys[r]
        for offset in range(1, 8):
            yield keys[(r + offset) % 15], keys[(r - offset) % 15]


def _story(kind, variant, a, b, x, y):
    """Two questions per context. The correct answer necessarily changes."""
    if kind == "qa":
        if variant:
            context = f"Сегодня {x} купила {a}, а {y} купила {b}. "
        else:
            context = f"{a} купила {x}. {b} купила {y}. "
        question = "Что купила {}?"
    else:
        if variant:
            # b preserves the old value, even after a is overwritten.
            context = f"{a} = {x}\n{b} = {a}\n{a} = {y}\n"
            x, y = y, x
        else:
            context = f"{a} = {x}\n{b} = {y}\n"
        question = "Что выведет print({})?"
    return [(kind, context + question.format(key) + _SUFFIX, value)
            for key, value in ((a, x), (b, y))]


def _draw(rng, split, kind, keys, values, n):
    pairs = list(_pairs(keys, split))
    answers = list(permutations(values, 2))
    capacity = len(pairs) * len(answers) * 4  # two key orders × two variants
    if n > capacity and split != "train":
        raise ValueError(f"too many unique {split} contexts: {n} > {capacity}")
    while n:
        k = min(n, capacity)
        for index in rng.sample(range(capacity), k):
            index, variant = divmod(index, 2)
            index, reverse = divmod(index, 2)
            pair, answer = divmod(index, len(answers))
            a, b = pairs[pair]
            if reverse:
                a, b = b, a
            rows = _story(kind, variant, a, b, *answers[answer])
            rng.shuffle(rows)
            yield rows
        n -= k


def make_examples(seed: int, split: str, count: int) -> list[tuple[str, str, str]]:
    """Return (kind, prompt, answer) triples, without an end marker.

    Each block of four contains both questions about one Russian story and
    one Python snippet, interleaved as QA, Python, QA, Python. Use a multiple
    of four for paired scoring. Only the prompt is input at inference.
    """
    if split not in _ROUNDS or count < 0:
        raise ValueError("use train, val or test and a nonnegative count")
    rng = random.Random(f"{split}:{seed}")
    n = (count + 3) // 4
    qa = _draw(rng, split, "qa", _NAMES, _ITEMS, n)
    py = _draw(rng, split, "python", _VARS, _DIGITS, n)
    result = []
    for (q1, q2), (p1, p2) in zip(qa, py):
        result.extend((q1, p1, q2, p2))
    return result[:count]


# Fixed grammar, independent of validation and test corpora.
ALPHABET = "".join(sorted(set(
    "".join(_NAMES + _ITEMS) + _VARS + _DIGITS
    + "".join(_story(kind, variant, "", "", "", "")[0][1]
              for kind in ("qa", "python") for variant in (0, 1))
)))
