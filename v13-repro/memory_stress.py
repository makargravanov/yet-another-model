"""Exploratory test for the word-memory checkpoints, outside training templates."""
import argparse
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0, str(Path(__file__).parent / "memory_followup"))
from check_free import generate, load  # noqa: E402
from mixed_data import _ITEMS, _NAMES, _pairs  # noqa: E402

NEW = ("Кина", "Лера", "Валя", "Ната", "Жана", "Дина", "Мила", "Рая")


def records(label):
    rng = random.Random(551)
    names = list(_pairs(_NAMES, "test"))
    for i in range(128):
        a, b = names[i % len(names)]
        if label == "unseen_names":
            a, b = rng.sample(NEW, 2)
        x, y = rng.sample(_ITEMS, 2)
        infix = {"filler_two": " с утра", "filler_four": " сегодня с утра снова"}.get(label, "")
        for first, second in ((x, y), (y, x)):
            story = f"{a}{infix} купила {first}. {b}{infix} купила {second}."
            for name, value in ((a, first), (b, second)):
                yield f"{story} Что купила {name}?\nОтвет: ", value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("memory_followup/runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/memory-stress.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {}
    for kind in ("gru", "now", "later"):
        for seed in (17, 83):
            name = f"{kind}-{seed}"
            model, mode = load(args.weights / (name + ".pt"))
            metrics = report[name] = {}
            for label in ("control", "unseen_names", "filler_two", "filler_four"):
                items = list(records(label))
                predicted, ended = generate(model, mode, [p for p, _ in items])
                hits = [e and actual == want for ((_, want), actual, e) in zip(items, predicted, ended)]
                metrics[label] = {
                    "correct": sum(hits), "questions": len(hits),
                    "all_four_correct": sum(all(hits[i:i+4]) for i in range(0, len(hits), 4)),
                    "stories": len(hits)//4,
                    "example": [[p, y, a] for ((p, y), a) in zip(items[:2], predicted[:2])],
                }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
