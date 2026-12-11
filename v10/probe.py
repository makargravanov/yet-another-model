"""Ask multiple late questions of a single, frozen state without rereading the code."""

import argparse
import json
import random
from pathlib import Path

import torch

from corpus import ARGS, Example, partition
from run import batch, load


def programs(width, n=64):
    rng = random.Random(5748 + width)
    examples = {}
    while len(examples) < n:
        names = rng.sample(ARGS, width)
        digits = rng.sample(range(10), width)
        source = "\n".join(f"{name} = {digit}" for name, digit in zip(names, digits))
        if partition(source) == "test":
            examples[source] = [
                Example(source, f"Что напечатает print({name})?", str(value))
                for name, value in zip(names, digits)
            ]
    return list(examples.values())


@torch.inference_mode()
def measure(model, codec, width):
    programs_by_question = list(zip(*programs(width)))
    first, _, _, _ = batch(codec, programs_by_question[0])
    if model.kind != "dense":
        state = model.observe(first)[2]
        del first
    correct = []
    example = {"source": programs_by_question[0][0].first, "queries": []}
    for rows in programs_by_question:
        late = torch.tensor([[codec.SEP] + codec.encode(r.late) for r in rows])
        if model.kind == "dense":
            memory, mask = model.encode(first, late)
        else:
            memory, mask, _ = model.observe(late, state)
        tokens = model.generate(memory, mask, limit=40).tolist()
        matches = []
        for i, (row, ids) in enumerate(zip(rows, tokens)):
            expected = codec.encode(row.answer) + [codec.END]
            matches.append(ids[: len(expected)] == expected)
            if i == 0:
                example["queries"].append(
                    {"late": row.late, "expected": row.answer, "got": codec.decode(ids)}
                )
        correct.append(matches)
    return {
        "correct": sum(map(sum, correct)),
        "correct_per_position": [sum(matches) for matches in correct],
        "questions": width * len(rows),
        "all_correct": sum(map(all, zip(*correct))),
        "programs": len(rows),
        "example": example,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("width.json"))
    args = p.parse_args()
    torch.set_num_threads(1)
    results = {}
    for path in args.paths:
        model, codec = load(path)
        results[path.stem] = {width: measure(model, codec, width) for width in (2, 3, 4, 6, 8)}
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
