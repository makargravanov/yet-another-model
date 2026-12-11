"""Measure whether old v13 checkpoints bind a question to the right fact.

The model scores both full candidate answers, including EOS. No weights are
changed and no answer candidates appear in the model's prompt. Forced choice
diagnoses ranking, not free-generation accuracy.
"""
import argparse
import json
import random
from collections import defaultdict
from itertools import product
from pathlib import Path
import torch
from corpus import Vocabulary
from mixed_data import _ITEMS, _NAMES, _pairs, make_examples
from models import build, predict


def matched_stories(count=128):
    rng = random.Random(925)
    names = list(_pairs(_NAMES, "test"))
    stories = []
    for i in range(count):
        a, b = names[i % len(names)]
        if (i // len(names)) % 2:
            a, b = b, a
        first, second = rng.sample(_ITEMS, 2)
        for label, template in (
            ("key_before_value", "Сегодня {a} купила {x}, а {b} купила {y}."),
            ("value_before_key", "Сегодня {x} купила {a}, а {y} купила {b}."),
        ):
            prompts = {}
            for replaced, name in product((False, True), (a, b)):
                x, y = (second, first) if replaced else (first, second)
                context = template.format(a=a, b=b, x=x, y=y)
                prompts[replaced, name] = f"{context} Что купила {name}?\nОтвет: "
            stories.append((label, prompts, (a, b), first, second))
    return stories


@torch.inference_mode()
def score_choices(model, kind, vocab, records):
    result = []
    for j in range(0, len(records), 64):
        group = records[j:j+64]
        seq = [vocab.encode(prompt + answer + "\0") for prompt, answer in group]
        padded = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True)
        scores = predict(model, kind, padded[:, :-1]).log_softmax(-1)
        for i, (prompt, answer) in enumerate(group):
            lo = len(prompt) - 1
            targets = padded[i, lo+1:lo+2+len(answer)]
            result.append(float(scores[i, lo:lo+len(targets)].gather(1, targets[:, None]).sum()))
    return result


def distance(model, kind, vocab, prompts):
    batch = [(p, v) for p, a, b in prompts for v in (a, b)]
    scores = score_choices(model, kind, vocab, batch)
    return [a - b for a, b in zip(scores[::2], scores[1::2])]


def record(report, label, values):
    current = report[label]
    for name, value in values.items():
        current[name] += value
    current["stories"] += 1


def matched_metrics(model, kind, vocab):
    samples = matched_stories()
    prompts = [(p, x, y) for (_, ps, _, x, y) in samples for p in ps.values()]
    margins = distance(model, kind, vocab, prompts)
    report = defaultdict(lambda: defaultdict(int))
    for i, (label, _, _, _, _) in enumerate(samples):
        first, second, swap_first, swap_second = margins[4*i:4*i+4]
        record(report, label, {
            "questions_correct": sum((first > 0, second < 0, swap_first < 0, swap_second > 0)),
            "both_before_swap": int(first > 0 and second < 0),
            "all_four_correct": int(first > 0 > second and swap_first < 0 < swap_second),
            "sign_flips_on_question_original": int(first * second < 0),
            "mean_original_query_delta": first-second,
        })
    for row in report.values():
        row["mean_original_query_delta"] /= row["stories"]
    return report


def original_metrics(model, kind, vocab):
    records = make_examples(917, "test", 512)
    groups = []
    for i in range(0, len(records), 4):
        for j in (i, i+1):
            (family, p, a), (_, q, b) = records[j], records[j+2]
            label = ("value_before_key" if p.startswith("Сегодня") else "key_before_value") if family == "qa" else ("overwrite" if p.count(" = ") == 3 else "direct")
            groups.append((family + "/" + label, p, q, a, b))
    margins = distance(model, kind, vocab, [(prompt, a, b) for _, p, q, a, b in groups for prompt in (p, q)])
    report = defaultdict(lambda: defaultdict(int))
    for i, (label, _, _, _, _) in enumerate(groups):
        first, second = margins[2*i:2*i+2]
        record(report, label, {
            "questions_correct": int(first > 0) + int(second < 0),
            "both_correct": int(first > 0 > second),
            "sign_flips_on_question": int(first * second < 0),
            "mean_query_delta": first-second,
        })
    for row in report.values():
        row["mean_query_delta"] /= row["stories"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/memory-diagnostic.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {}
    for seed, source in product((17, 83), ("transformer", "graph")):
        checkpoint = torch.load(args.runs / f"mixed-{source}-{seed}.pt", weights_only=True)
        vocab = Vocabulary([])
        vocab.chars = checkpoint["vocab"]
        vocab.ids = {c: i for i, c in enumerate(vocab.chars)}
        model = build(source, len(vocab.chars)).eval()
        model.load_state_dict(checkpoint["weights"])
        for kind in (source, "gru") if source == "graph" else (source,):
            name = "graph_edges_off" if kind == "gru" else kind
            results[f"{name}-{seed}"] = {
                "original": original_metrics(model, kind, vocab),
                "matched": matched_metrics(model, kind, vocab),
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
