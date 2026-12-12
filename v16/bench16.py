"""Greedy test on identical paired questions, including precomputation and interventions."""

import argparse
import json
import random
from collections import defaultdict

import torch

from session16 import Session
from workspace import ROOT, load

# isort: split
from benchmark import tests
from dataset import eval_sets
from mixed import NAMES
from stress import replace


def extended(base, depth):
    rng = random.Random(3471)
    groups = []
    for group in base:
        code = group[0][0]
        prev = [row[1][6] for row in group]
        extra = rng.sample(list("cdefghjlmoqsuw"), 2 * (depth - 3))
        for i in range(0, len(extra), 2):
            current = extra[i : i + 2]
            lines = [f"{a} = {b}\n" for a, b in zip(current, prev)]
            rng.shuffle(lines)
            code += "".join(lines)
            prev = current
        groups.append([(code, f"print({n})\n", row[2]) for n, row in zip(prev, group)])
    return groups


def scenarios():
    old = eval_sets()
    extra = tests()
    cases = {
        k: old[k]
        for k in (
            "spaces_1",
            "spaces_4",
            "spaces_8",
            "code_3",
            "copy_and_reassign",
            "chain_1",
            "chain_2",
            "ask_0",
            "ask_1",
            "ask_2",
            "ask_3",
        )
    }
    for name in ("overwrite", "common_prefix", "common_suffix", "code_renamed", "tabs"):
        cases[name] = extra[name]
    for name, chars in (
        ("fresh", "cdejloqs"),
        ("prefix", ["item_" + n for n in NAMES]),
        ("suffix", [n + "_item" for n in NAMES]),
    ):
        cases[name] = [replace(g, NAMES, chars) for g in old["ask_3"]]
    for n in (4, 6, 8):
        cases[f"extra_{n}"] = extended(old["ask_3"], n)
    return cases


def packed(rows):
    by_size = defaultdict(list)
    for i, (f, q, a) in enumerate(rows):
        by_size[len(f), len(q)].append(i)
    for indices in by_size.values():
        for i in range(0, len(indices), 64):
            yield indices[i : i + 64]


def encode(alpha, texts):
    return torch.tensor([alpha.encode(s) for s in texts])


def swapped(text):
    a, b = [row[-1] for row in text.splitlines()[:2]]
    return text.translate(str.maketrans(a + b, b + a))


@torch.inference_mode()
def answer(net, alpha, rows, before=0, after=4, donor=False):
    """No answer characters are passed into either branch."""
    out = [""] * len(rows)
    for idx in packed(rows):
        facts, queries, expected = zip(*(rows[i] for i in idx))
        session = Session(net, alpha)
        session.ingest(encode(alpha, facts))
        session.think(before)
        if donor:
            # Swap only the latent slot values. Original edges, frozen LM and question are intact.
            twin = Session(net, alpha)
            twin.ingest(encode(alpha, [swapped(f) for f in facts]))
            twin.think(before)
            assert torch.equal(session.workspace.symbols, twin.workspace.symbols)
            session.workspace.work = twin.workspace.work.clone()
        if queries[0]:
            session.ingest(encode(alpha, queries))
        tokens = []
        for i in range(max(map(len, expected))):
            session.think(after if i == 0 else (4 if before or after else 0))
            ids = session.probabilities().argmax(-1)
            tokens.append(ids)
            session.ingest(ids[:, None])
        raw = torch.stack(tokens, dim=1).tolist()
        for j, seq in zip(idx, raw):
            out[j] = alpha.decode(seq[: len(rows[j][2])])
    return out


def measure(net, alpha, groups, **options):
    rows = [row for group in groups for row in group]
    pred = answer(net, alpha, rows, **options)
    hits = [p == row[2] for row, p in zip(rows, pred, strict=True)]
    width = len(groups[0])
    joint = sum(all(hits[i : i + width]) for i in range(0, len(rows), width))
    samples = [0]
    if not all(hits):
        samples.append(hits.index(False))
    return {
        "hits": sum(hits),
        "n": len(hits),
        "joint": joint,
        "groups": len(groups),
        "outcomes": "".join(str(int(h)) for h in hits),
        "sample": [
            {"input": rows[i][0], "query": rows[i][1], "expected": rows[i][2], "output": pred[i]}
            for i in sorted(set(samples))
        ],
    }


def run(path):
    net, alpha = load(path)
    sets = scenarios()
    out = {"full": {name: measure(net, alpha, g) for name, g in sets.items()}}
    print(path.stem, {k: v["hits"] for k, v in out["full"].items()}, flush=True)
    long = sets["ask_3"]
    out["early"] = {}
    for k in (0, 1, 2, 3):
        out["early"][str(k)] = measure(net, alpha, long, before=k, after=1)
    out["depths"] = {}
    for n in (0, 1, 2, 3, 4, 6, 8):
        out["depths"][str(n)] = measure(
            net, alpha, sets[f"ask_{n}" if n <= 3 else f"extra_{n}"], after=n + 1
        )
    if net.commit:
        out["baseline"] = {name: measure(net, alpha, g, after=0) for name, g in sets.items()}
        out["swap"] = measure(net, alpha, long, before=3, after=1, donor=True)
        rows = [row for group in long for row in group]
        twin = answer(net, alpha, rows, before=3, after=1, donor=True)
        out["swap"]["matches_donor"] = sum(p == rows[i ^ 1][2] for i, p in enumerate(twin))
        net.commit = False
        out["ablate"] = {f"ask_{i}": measure(net, alpha, sets[f"ask_{i}"]) for i in range(4)}
        net.commit = True
    print(
        path.stem,
        "early",
        [e["hits"] for e in out["early"].values()],
        "depths",
        [e["hits"] for e in out["depths"].values()],
        flush=True,
    )
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    (dest / f"{path.stem}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    torch.set_num_threads(1)
    for path in p.parse_args().paths:
        run(path)
