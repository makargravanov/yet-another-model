"""Greedy decoding on paired questions. Only test construction sees the original programs."""

import argparse
import json
from pathlib import Path

import torch

from objects import ROOT, load, load_stop
from samples import render
from session17 import Session

# isort: split
from bench16 import encode, packed, scenarios, swapped
from mixed import NAMES
from stress import replace


def natural(group, names):
    result = []
    rename = dict(zip(NAMES, names, strict=True))
    for f, q, a in group:
        pairs = [
            (rename[k], rename.get(v, v)) for k, v in (line.split(" = ") for line in f.splitlines())
        ]
        ex = render(pairs, rename[q[6]], a[0], natural=True)
        facts, query = ex.text.rsplit("\n", 2)[:2]
        result.append((facts + "\n", query + "\n", a))
    return result


def suite():
    cases = scenarios()
    new = {
        "middle": [f"val_{c}_ref" for c in NAMES],
        "long_middle": [f"account_balance_{c}_record_id" for c in NAMES],
        "anagram": ["abcd", "dcba", "bacd", "bdca", "cadb", "cdba", "dacb", "acbd"],
        "indexes": [f"node_{i:03d}" for i in range(8)],
        "upper": [f"ID_{c}" for c in "ABCDEFGH"],
        "single_upper": list("ABCDEFGH"),
    }
    for k, names in new.items():
        cases[k] = [replace(g, NAMES, names) for g in cases["ask_3"]]
    for k, names in [
        ("names", ["Вики", "Лены", "Риты", "Нины", "Веры", "Любы", "Кати", "Жени"]),
        (
            "full_names",
            [a + " " + b for a in ("Вики", "Лены", "Риты", "Кати") for b in ("Рыжовой", "Лесиной")],
        ),
    ]:
        cases[k] = [natural(g, names) for g in cases["ask_3"]]
    return cases


def summarize(rows, answers, width):
    bits = [p == a for (_, _, a), p in zip(rows, answers, strict=True)]
    examples = [0]
    if not all(bits) and bits[0]:
        examples.append(bits.index(False))
    return {
        "n": len(rows),
        "hits": sum(bits),
        "groups": len(rows) // width,
        "joint": sum(all(bits[i : i + width]) for i in range(0, len(bits), width)),
        "outcomes": "".join(str(int(v)) for v in bits),
        "sample": [
            {"input": rows[i][0], "query": rows[i][1], "expected": rows[i][2], "output": answers[i]}
            for i in examples
        ],
    }


@torch.inference_mode()
def measure(net, groups, steps=4, before=0, stopper=None, compact=True, change=None):
    rows = [row for group in groups for row in group]
    answers = [""] * len(rows)
    counts = []
    slots = []
    exhausted = 0
    for idx in packed(rows):
        f, q, a = zip(*(rows[i] for i in idx))
        s = Session(net, compact)
        s.ingest(encode(net.alpha, f))
        s.think(before)
        if change == "donor":
            twin = Session(net, compact)
            twin.ingest(encode(net.alpha, [swapped(text) for text in f]))
            twin.think(before)
            if not torch.equal(s.state.strength > 0.0, twin.state.strength > 0.0):
                raise ValueError("Donor allocation did not match")
            s.state.work = twin.state.work.clone()
        if q[0]:
            s.ingest(encode(net.alpha, q))
        slots.extend((s.state.strength >= 0.5).sum(-1).tolist())
        if change == "unlink":
            s.state.edges.zero_()
        predictions = []
        for j in range(max(map(len, a))):
            if stopper is not None:
                n, capped = s.settle(stopper)
                if j == 0:
                    counts.extend(n.tolist())
                    exhausted += int(capped.sum())
            else:
                s.think(steps if j == 0 else 4)
            ids = s.probabilities().argmax(-1)
            predictions.append(ids)
            s.ingest(ids[:, None])
        sequences = torch.stack(predictions, -1).tolist()
        for i, seq, target in zip(idx, sequences, a, strict=True):
            answers[i] = net.alpha.decode(seq[: len(target)])
    out = summarize(rows, answers, len(groups[0]))
    out["mean_slots"] = sum(slots) / len(slots)
    if change == "donor":
        out["donor"] = sum(p == rows[i ^ 1][2] for i, p in enumerate(answers))
    if stopper is not None:
        out.update(
            mean_steps=sum(counts) / len(counts),
            capped=exhausted,
            histogram=torch.bincount(torch.tensor(counts), minlength=17)[1:].tolist(),
        )
    return out


def evaluate(path):
    sets = suite()
    net = load(path)
    guided = path.stem.startswith("guided-")
    results = {}
    core = (
        "ask_3",
        "fresh",
        "prefix",
        "suffix",
        "middle",
        "copy_and_reassign",
        "names",
        "full_names",
        "anagram",
        "indexes",
    )
    results["fixed"] = {
        k: measure(net, v) for k, v in sets.items() if k in core or guided or k == "spaces_1"
    }
    print(path, "fixed", {k: v["hits"] for k, v in results["fixed"].items()}, flush=True)
    if path.stem.startswith("answer-"):
        results["dense"] = {
            k: measure(net, sets[k], compact=False)
            for k in ("ask_3", "spaces_1", "prefix", "copy_and_reassign")
        }
    if guided:
        halt = load_stop(path)
        results["automatic"] = {
            k: measure(net, sets[k], stopper=halt)
            for k in (
                *core,
                "ask_0",
                "ask_1",
                "ask_2",
                "extra_4",
                "extra_6",
                "extra_8",
                "long_middle",
                "single_upper",
            )
        }
        print(
            path,
            "automatic",
            {k: (v["hits"], round(v["mean_steps"], 2)) for k, v in results["automatic"].items()},
            flush=True,
        )
        results["early"] = {str(i): measure(net, sets["ask_3"], before=i, steps=1) for i in range(4)}
        results["donor"] = measure(net, sets["ask_3"], before=3, steps=1, change="donor")
        results["unlink"] = {
            k: measure(net, sets[k], change="unlink") for k in ("ask_0", "ask_3", "suffix")
        }
        results["depths"] = {str(n): measure(net, sets[f"extra_{n}"], steps=n + 1) for n in (4, 6, 8)}
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    (dest / (path.stem + ".json")).write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    for path in p.parse_args().paths:
        evaluate(path)
