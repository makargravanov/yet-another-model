"""Measure the learned gates and links, and intervene on span composition at inference."""

import argparse
import json
from pathlib import Path

import torch

from bench17 import suite
from objects import ROOT, load
from samples import render

# isort: split
from bench16 import encode, packed


def reference(row):
    """External annotations for diagnostics only. Model input always remains raw text."""
    facts, query, answer = row
    if facts.startswith("Код "):
        pairs = []
        for line in facts.splitlines():
            key, value = line.removeprefix("Код ").removesuffix(".").split(": ")
            pairs.append((key, value.removeprefix("как у ")))
        name = query.removeprefix("Какой код у ").removesuffix("?\n")
        ex = render(pairs, name, answer[0], natural=True)
    else:
        pairs = [tuple(line.split(" = ")) for line in facts.splitlines()]
        name = query[6:-2]
        ex = render(pairs, name, answer[0])
    assert ex.text == facts + query
    last = {}
    refs = []
    for i, (k, v) in enumerate(pairs):
        refs.append(last.get(v, -1))
        last[k] = i
    return ex.labels, refs, last[name]


@torch.inference_mode()
def inspect(net, groups):
    rows = [row for group in groups for row in group]
    mem = net.objects
    n = len(rows)
    correct = torch.zeros(4, dtype=torch.long)
    exact = matched = cells = ordered = last_only = bag = 0
    for idx in packed(rows):
        x = encode(net.alpha, [rows[i][0] + rows[i][1] for i in idx])
        y = encode(net.alpha, [rows[i][2] for i in idx])
        labels, links, q = zip(*(reference(rows[i]) for i in idx))
        state, _, flags = mem.ingest(net.emb, x)
        correct += ((flags >= 0) == torch.tensor(labels)).all(1).sum(0)
        counts = (state.strength > 0).sum(1)
        expected = len(links[0])
        ok = counts == expected
        cells += int(ok.sum())
        if state.edges.size(1) >= expected:
            edges = state.edges[:, :expected]
            # Treat the remaining mass as a direct literal, indexed by -1.
            best = torch.cat((1 - edges.sum(-1, True), edges), -1).argmax(-1) - 1
            right = (best == torch.tensor(links)).all(-1) & ok
            matched += int(right.sum())
            exact += int((right & (mem.address(state)[:, 0].argmax(1) == torch.tensor(q))).sum())

        def score(t, y=y):
            for _ in range(4):
                mem.tick(t)
            raw = mem.scores(net.emb, mem.read(t))
            return int((raw.argmax(1) == y[:, 0]).sum())

        ordered += score(state)
        for intervention in ("last", "bag"):
            original = mem.spans

            def ablate(emb, take, span, mode=intervention):
                sequence = []
                for e, g in zip(emb.unbind(1), take.unbind(1)):
                    sequence.append(span)
                    span = g * (e + span if mode == "bag" else e)
                return torch.stack(sequence, 1), span

            try:
                mem.spans = ablate
                value = score(mem.ingest(net.emb, x)[0])
            finally:
                mem.spans = original
            if intervention == "last":
                last_only += value
            else:
                bag += value
    return {
        "n": n,
        "correct_all_positions": dict(zip(("inside", "key", "allocate", "query"), correct.tolist())),
        "cell_count": cells,
        "all_links": matched,
        "all_links_and_question": exact,
        "digit_ordered": ordered,
        "digit_last_only": last_only,
        "digit_no_shift": bag,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    sets = suite()
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    for path in p.parse_args().paths:
        net = load(path)
        out = {
            k: inspect(net, sets[k])
            for k in (
                "ask_3",
                "fresh",
                "prefix",
                "suffix",
                "middle",
                "long_middle",
                "anagram",
                "indexes",
                "copy_and_reassign",
                "upper",
                "names",
                "full_names",
            )
        }
        print(
            path.stem,
            {
                k: (
                    v["all_links_and_question"],
                    v["digit_ordered"],
                    v["digit_last_only"],
                    v["digit_no_shift"],
                )
                for k, v in out.items()
            },
            flush=True,
        )
        (dest / (path.stem + ".links.json")).write_text(json.dumps(out, indent=2) + "\n")
