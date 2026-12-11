"""Check changed syntax outside the training language and actual streaming behavior."""

import json
from pathlib import Path

import torch

from bench import measure, snapshots
from dataset import Sample
from temporal import load


def extra_sets():
    groups = {
        key: []
        for key in ["parentheses", "triple", "addition", "multi_digit", "spacing", "untrained_question"]
    }
    for i in range(100):
        a, b = i // 10, i % 10
        for key, source, q, answer in [
            ("parentheses", f"x{i} = {a}\ny = (x{i})", "Чему равно y?", a),
            ("triple", f"x{i} = {a}\ny = (((x{i})))", "Чему равно y?", a),
            ("addition", f"x = {a}\ny = {b}\nz = x + y", "Чему равно z?", a + b),
            ("multi_digit", f"counter = {10 + i}", "Чему равно counter?", 10 + i),
            ("spacing", f"amount{i}={b}\nsaved =amount{i}\namount{i}= {a}", "Чему равно saved?", b),
            ("untrained_question", f"amount = {b}\nsaved = amount\namount = {a}", "What is saved?", b),
        ]:
            groups[key].append([Sample(source, q, str(answer))])
    return groups


@torch.inference_mode()
def incremental(model, codec):
    groups = snapshots()
    lines = [g[0].source.splitlines() for g in groups]
    state = model.store([row[0] for row in lines])
    correct = 0
    count = 0
    for i, chunk in enumerate(list(zip(*lines))[1:]):
        state = model.append(state, chunk)
        if i % 2 == 0:
            continue
        for j in [i // 2, -1]:
            queries = [g[j].question for g in groups]
            ids, _, halts = model.ask(state, queries)
            expected = i // 2 if j != -1 else i // 2 + 1
            correct += sum(
                codec.decode(idx) == g[expected].answer and h
                for idx, g, h in zip(ids.tolist(), groups, halts.tolist())
            )
            count += len(groups)
    return {"correct": correct, "questions": count}


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = {}
    for seed in ["single-17", "single-83", "varied-17", "varied-83"]:
        model, codec = load(f"{seed}.pt")
        result[seed] = {"stream": incremental(model, codec)}
        for name, rows in extra_sets().items():
            result[seed][name] = measure(model, codec, rows)
        print(seed, {k: r["correct"] for k, r in result[seed].items()})
    Path("boundaries.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
