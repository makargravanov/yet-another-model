"""Free-running confirmation: no teacher forcing or restricted answer choices."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import torch

from run import CHARS, IDS, build, correct, encode, group, links, make_examples, scores


@torch.no_grad()
def generate(model, mode, prompts, max_steps=12):
    by_length = defaultdict(list)
    for i, prompt in enumerate(prompts):
        by_length[len(prompt)].append(i)
    responses = [""] * len(prompts)
    ended = [False] * len(prompts)
    for indices in by_length.values():
        for start in range(0, len(indices), 64):
            active = indices[start:start+64]
            for _ in range(max_steps):
                if not active:
                    break
                texts = [prompts[i] + responses[i] for i in active]
                x = torch.tensor([[IDS[c] for c in s] for s in texts])
                edges = torch.tensor([links(s) for s in texts])
                next_id = model(x, edges, mode)[:, -1].argmax(-1)
                for i, token in zip(active, next_id.tolist()):
                    if token:
                        responses[i] += CHARS[token]
                    else:
                        ended[i] = True
                active = [i for i in active if not ended[i]]
    return responses, ended


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    assert CHARS == checkpoint["chars"]
    model = build(checkpoint["mode"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["mode"]


def check(path, test):
    model, mode = load(path)
    output, ended = generate(model, mode, [p for _, p, _ in test])
    hits = [done and response == row[2] for done, response, row in zip(ended, output, test)]
    assert hits == correct(model, mode, encode(test))
    report = {"exact": scores(test, hits), "no_eos": ended.count(False), "pairs": {}}
    for i, row in enumerate(test):
        if i % 4 >= 2:
            continue
        label = group(row)
        key = label + ("_both" if hits[i] and hits[i+2] else "_miss")
        if key not in report["pairs"]:
            report["pairs"][key] = [
                dict(prompt=test[j][1], expected=test[j][2], observed=output[j], eos=ended[j])
                for j in (i, i+2)
            ]
    print(path, report["exact"]["overall"], flush=True)
    path.with_suffix(".free.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    test = make_examples(503, "test", 1024)
    if len(sys.argv) == 2:
        model, mode = load(Path(sys.argv[1]))
        output, ended = generate(model, mode, [sys.stdin.read()])
        print(output[0])
    else:
        for path in sorted(Path("runs").glob("*.pt")):
            check(path, test)
