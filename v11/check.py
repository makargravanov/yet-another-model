"""Held-out greedy evaluation. Only input strings are passed to the model."""

import argparse
import json
import random
from pathlib import Path

import torch

from adaptive import load, texts
from base import evaluation, programs
from tasks import Case, examples, test_pairs


def original(item, depth):
    # v10 labels give only the final answer. The placeholder sets reference depth for scoring.
    return Case(item.first, item.late, ("",) * (depth + 1) + (item.answer,))


def groups(rows, n=64):
    for i in range(0, len(rows), n):
        yield rows[i : i + n]


@torch.inference_mode()
def measure(model, codec, sets, zero_slots=False, **options):
    """Encode each source once. Reuse its state for all independent questions."""
    width = len(sets[0])
    all_predictions = []
    for group in groups(sets):
        state = model.store(texts(codec, [rows[0].source for rows in group]))
        if zero_slots:
            state = (torch.zeros_like(state[0]), state[1])
        ids = torch.arange(len(group)).repeat_interleave(width)
        rows = [item for row in group for item in row]
        for offset in range(0, len(rows), 128):
            selected = ids[offset : offset + 128]
            subset = rows[offset : offset + 128]
            q = texts(codec, [r.question for r in subset])
            memory, mask, stats = model.answer_state(q, tuple(t[selected] for t in state), **options)
            answers = model.generate(memory, mask, limit=40).tolist()
            for item, answer, steps, halted in zip(
                subset, answers, stats["reads"].tolist(), stats["halted"].tolist()
            ):
                expected = codec.encode(item.answer) + [codec.END]
                all_predictions.append(
                    {
                        "source": item.source,
                        "question": item.question,
                        "expected": item.answer,
                        "output": codec.decode(answer),
                        "correct": answer[: len(expected)] == expected,
                        "reads": steps,
                        "required": len(item.path) - 1,
                        "halted": halted,
                    }
                )
    preds = all_predictions
    misses = [p for p in preds if not p["correct"]]
    return {
        "questions": len(preds),
        "sources": len(sets),
        "correct": len(preds) - len(misses),
        "all_correct": sum(all(p["correct"] for p in group) for group in groups(preds, width)),
        "correct_per_position": [sum(p["correct"] for p in preds[i::width]) for i in range(width)],
        "matching_stop": sum(p["halted"] and p["reads"] == p["required"] for p in preds),
        "exhausted": sum(not p["halted"] for p in preds),
        "mean_reads": round(sum(p["reads"] for p in preds) / len(preds), 3),
        "example": preds[0],
        "failure": misses[0] if misses else None,
    }


def evaluate(path):
    model, codec = load(path)
    results = {}

    def run(key, data, **options):
        results[key] = measure(model, codec, data, **options)
        print(
            path.stem,
            key,
            *(results[key][field] for field in ("correct", "questions", "matching_stop", "exhausted")),
            flush=True,
        )

    for depth in (0, 1, 2, 3, 4, 5, 6, 8, 10):
        data = test_pairs(depth)
        run(f"depth_{depth}", data)
        if depth in (4, 10):
            run(f"limit1_{depth}", data, budget=1)
            run(f"erase_{depth}", data, erase=True)
            run(f"no_slots_{depth}", data, zero_slots=True)
            run(f"fixed5_{depth}", data, budget=5, fixed=True)
        if depth == 10:
            run("limit5_10", data, budget=5)
    old = evaluation()
    for depth in range(4):
        rows = old[f"print_{depth}"]
        run(f"old_depth_{depth}", [[original(row, depth) for row in pair] for pair in groups(rows, 2)])
    for width in (2, 3, 4, 6, 8):
        run(f"old_width_{width}", [[original(x, 0) for x in group] for group in programs(width)])
    rng = random.Random(310224)
    for width in (10, 16, 24):
        run(f"width_{width}", [examples(rng, width, 0, "test", branch=True) for _ in range(64)])
    # Same exact input and length. Ask about every depth, including intermediate variables.
    run("mixed_depth", [examples(rng, 6, 10, "test", branch=True) for _ in range(32)])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    for path in args.paths:
        scores = evaluate(path)
        path.with_suffix(".results.json").write_text(
            json.dumps(scores, indent=2, ensure_ascii=False) + "\n"
        )
