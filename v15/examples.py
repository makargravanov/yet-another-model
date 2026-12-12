"""Trace matched questions on the first long held-out program."""

import json

import torch

from adaptive import ROOT, load

# isort: split
from dataset import eval_sets
from predict import Reader


def trace_questions(name, seed, sets):
    model, alpha = load(ROOT / f"{name}-{seed}.pt")
    result = []
    for n in range(4):
        for facts, question, answer in sets[f"ask_{n}"][0]:
            reader = Reader(model, alpha)
            reader.feed(facts)
            reader.phase = "question"
            reader.feed(question)
            reader.phase = "output"
            output = reader.generate(2, temp=0)
            result.append(
                {
                    "facts": facts,
                    "question": question,
                    "target": answer,
                    "prediction": output,
                    "copies": n,
                    "steps": [t["reads"] for t in reader.trace],
                }
            )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    cases = eval_sets()
    traces = {}
    for name in ("adaptive", "free", "fixed"):
        for seed in (17, 83):
            rows = trace_questions(name, seed, cases)
            label = f"{name}-{seed}"
            traces[label] = rows
            print(label, [(row["prediction"].strip(), row["steps"][-5]) for row in rows], flush=True)
    (ROOT / "results" / "traces.json").write_text(
        json.dumps(traces, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
