"""Exploratory contrasts, deliberately outside the training generator."""
from itertools import permutations
import random

from mixed_data import _ITEMS, _NAMES, _pairs

LABELS = (
    "control", "distractor_before", "distractor_after",
    "repeat_names", "question_short",
)


def _clause(name, bought, carried, mode):
    if mode == "distractor_before":
        return f"{name} несла {carried} и купила {bought}."
    if mode == "distractor_after":
        return f"{name} купила {bought} и несла {carried}."
    return f"{name} купила {bought}."


def sample(label, stories=96):
    """For each unchanged question, swap only purchases, leaving distractors."""
    if label not in LABELS:
        raise ValueError(label)
    names = list(_pairs(_NAMES, "test"))
    rng = random.Random(7731)
    for i in range(stories):
        a, b = names[i % len(names)]
        bought = rng.sample(_ITEMS, 4)
        x, y, d, e = bought
        for first, second in permutations((x, y)):
            context = _clause(a, first, d, label) + " " + _clause(b, second, e, label)
            if label == "repeat_names":
                context += f" Сегодня {a} и {b} спали."
            for who, what in ((a, first), (b, second)):
                question = f"{who} купила что?" if label == "question_short" else f"Что купила {who}?"
                yield (f"{context} {question}\nОтвет: ", what)


def evaluate(predict, alphabet, stories=96):
    """Return all-four counterfactual scores from unrestricted generation."""
    metrics = {}
    for label in LABELS:
        rows = list(sample(label, stories))
        prompts = [p for p, _ in rows]
        unknown = set("".join(prompts)) - set(alphabet)
        if unknown:
            metrics[label] = {"unsupported": sorted(unknown)}
            continue
        responses, ended = predict(prompts)
        if len(responses) != len(rows) or len(ended) != len(rows):
            raise ValueError("one prediction per prompt required")
        hits = [done and actual == want for ((_, want), actual, done) in zip(rows, responses, ended)]
        metrics[label] = {
            "questions_correct": sum(hits), "questions": len(rows),
            "all_four_correct": sum(all(hits[i:i+4]) for i in range(0, len(hits), 4)),
            "stories": stories,
            "example": [[p, y, x] for ((p, y), x) in zip(rows[:2], responses[:2])],
        }
    return metrics
