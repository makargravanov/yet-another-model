"""Generate equal-length question pairs; training never uses evaluation-only layouts."""
import random
import re
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from mixed_data import ALPHABET as ORIGINAL, _NAMES, make_examples  # noqa: E402

RU = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
ALPHABET = "".join(sorted(set(ORIGINAL + RU + RU.upper() + "!?;:-")))
SHORT = ("", "там", "здесь", "на рынке", "в лавке", "по пути",
         "по пути домой", "рядом с домом")
LONG = ("по пути домой на рынке", "по пути домой в лавке",
        "на рынке рядом с домом", "в лавке рядом с домом")
SCENARIOS = ("familiar", "mixed", "post", "long", "old_qa", "python")


def clause(name, item, reverse, gap, post):
    first, last = (item, name) if reverse else (name, item)
    inside = ("купила", gap) if post else (gap, "купила")
    return " ".join(x for x in ("Сегодня", first, *inside, last) if x) + ". "


def render(pair, rng, layout):
    if layout == "old_qa":
        return pair
    names = [next(name for name in _NAMES if f"купила {name}?" in p) for p, _ in pair]
    reverse = rng.choice((True, False))
    story = ""
    for i, (name, (_, item)) in enumerate(zip(names, pair)):
        gap = rng.choice(LONG if layout == "long" else SHORT[1:] if layout == "post" else SHORT)
        direction = not reverse if layout == "mixed" and i else reverse
        story += clause(name, item, direction, gap, layout == "post")
    return [(f"{story}Что купила {name}?\nОтвет: ", value)
            for name, (_, value) in zip(names, pair)]


def examples(split, count, layout="train"):
    """Adjacent rows ask about different keys in exactly the same context."""
    if count % 4:
        raise ValueError("use a multiple of four")
    seed = {"train": 501, "val": 502, "test": 503}[split]
    rows = make_examples(seed, split, count)
    rng = random.Random(seed + 500)
    result = []
    seen = set()
    for i in range(0, len(rows), 4):
        qa = [rows[j][1:] for j in (i, i + 2)]
        code = [rows[j][1:] for j in (i + 1, i + 3)]
        if layout == "train":
            result.extend(render(qa, rng, "old_qa" if rng.random() < 0.2 else "familiar"))
            result.extend(code)
        else:
            pair = code if layout == "python" else render(qa, rng, layout)
            # Rendering may collapse distinct templates into one prompt.
            # Guard new test layouts; retain the exact older test rows.
            if layout not in ("old_qa", "python"):
                while not seen.isdisjoint(pair):
                    pair = render(qa, rng, layout)
                seen.update(pair + swapped(pair))
            result.extend(pair)
    return result


def swapped(rows):
    out = []
    for i, (p, a) in enumerate(rows):
        b = rows[i ^ 1][1]
        flip = {a: b, b: a}
        out.append((re.sub(r"\w+", lambda m: flip.get(m[0], m[0]), p), b))
    return out
