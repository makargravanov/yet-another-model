"""Read the two frozen final checkpoints and validation-only scores; no selection."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random

from architecture.lex import GROUPED, Vocabulary
from benchmark.evaluate import read_jsonl

from .prepare import BASE_SHA, CACHE, COMBINED, ROOT, TRAIN_SEED, VAL_SHA, fingerprint, require

RUNS = CACHE.parent / "runs"
ARMS = ("control", "independent")
STEPS = 1500
BATCH = 24


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lengths(vocab, row):
    bindings = vocab.bindings(row["prompt"])
    return (len(vocab.encode(row["prompt"], bindings)) + 2,
            len(vocab.encode(row["code"], bindings)) + 1)


def replay(rows, vocab, log=None):
    """Match architecture.common.shuffled_batches exactly, including partial end batches."""
    rng = random.Random(TRAIN_SEED)
    lens = [lengths(vocab, r) for r in rows]
    natural = [r["suite"] == "natural" for r in rows]
    order = list(range(len(rows)))
    log = log or {}
    step = examples = target_tokens = source_tokens = 0
    history = []
    exposure = Counter()
    while step < STEPS:
        rng.shuffle(order)
        window = 16 * BATCH
        epoch = dict(examples=0, natural=0, steps=0, natural_by_epoch_quintile=[0] * 5)
        for start in range(0, len(order), window):
            pool = order[start:start + window]
            pool.sort(key=lambda i: sum(lens[i]))
            buckets = [pool[j:j + BATCH] for j in range(0, len(pool), BATCH)]
            rng.shuffle(buckets)
            for batch in buckets:
                step += 1
                epoch["steps"] += 1
                for i in batch:
                    if natural[i]:
                        epoch["natural"] += 1
                        epoch["natural_by_epoch_quintile"][epoch["examples"] * 5 // len(rows)] += 1
                        exposure[rows[i]["original_id"]] += 1
                    epoch["examples"] += 1
                    examples += 1
                    source_tokens += lens[i][0]
                    target_tokens += lens[i][1]
                if step in log:
                    actual = log[step]
                    for name, value in (("examples", examples), ("source_tokens", source_tokens),
                                        ("target_tokens", target_tokens)):
                        require(actual[name] == value, f"Replay mismatch at {step}: {name}")
                if step == STEPS:
                    break
            if step == STEPS:
                break
        history.append(epoch)
    return dict(epochs=history, presentations=sum(exposure.values()), unique=len(exposure),
                unique_exposures_histogram=dict(sorted(Counter(exposure.values()).items())),
                steps=step, examples=examples, source_tokens=source_tokens, target_tokens=target_tokens)


def check_run(arm, summary, vocab):
    import torch

    folder = RUNS / arm
    config = read(folder / "config.json")
    expected = BASE_SHA if arm == "control" else summary["treatment"]["sha256"]
    for key, value in {"model": "rclock", "width": 96, "symbols": 8, "threads": 1,
                       "seed": TRAIN_SEED, "steps": STEPS, "batch": BATCH}.items():
        require(config[key] == value, f"Different {key} in {arm}")
    require(config["fingerprints"] == dict(train=expected, val=VAL_SHA,
                                           vocab_train=summary["vocabulary"]["sha256"]), "Data mismatch")
    require(fingerprint(ROOT / config["train"]) == expected, "Training file changed")
    checkpoint = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
    require(checkpoint["meta"]["step"] == STEPS and checkpoint["tokens"] == vocab.tokens,
            "Unexpected checkpoint/vocabulary")
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    steps = {event["step"]: event for event in events if event["event"] == "train"}
    stream = replay(list(read_jsonl(ROOT / config["train"]).values()), vocab, steps)
    final = steps[STEPS]
    return dict(params=config["params"], vocab_size=len(vocab.tokens),
                train_cpu_sec=final["train_cpu_sec"], train_wall_sec=final["train_wall_sec"],
                synthetic_val_nll=final["val_nll"], stream=stream)


def compare(split, rows):
    scores = []
    for arm in ARMS:
        folder = RUNS / arm
        stats = read(folder / (split + ".jsonl.metrics.json"))
        source = {"combined": COMBINED / "val.jsonl", "natural": CACHE / "internal-val.jsonl",
                  "fit": CACHE / "natural-train.jsonl"}[split]
        require(stats["step"] == STEPS and stats["input_sha256"] == fingerprint(source)
                and stats["checkpoint_sha256"] == fingerprint(folder / "last.pt"), "Prediction provenance")
        details = read_jsonl(folder / (split + "-details.jsonl"))
        require(details.keys() == rows.keys(), "Missing or unexpected predictions")
        scores.append(details)

    def paired(ids):
        cells = Counter()
        for uid in ids:
            before, after = [side[uid]["passed"] for side in scores]
            cells["both" if before and after else "control_only" if before else
                  "treatment_only" if after else "neither"] += 1
        by_arm = {}
        for arm, side in zip(ARMS, scores):
            by_arm[arm] = dict(passed=sum(side[k]["passed"] for k in ids),
                               exact=sum(side[k]["exact"] for k in ids),
                               statuses=Counter(side[k]["status"] for k in ids))
        return dict(n=len(ids), paired=cells, delta=cells["treatment_only"] - cells["control_only"],
                    **by_arm)

    result = paired(list(rows))
    if split == "combined":
        result["suites"] = {name: paired([k for k, r in rows.items() if r["suite"] == name])
                            for name in sorted({r["suite"] for r in rows.values()})}
    return result


def summarize():
    summary = read(CACHE / "manifest.json")
    vocab_rows = read_jsonl(CACHE / "vocab.jsonl")
    require(fingerprint(CACHE / "vocab.jsonl") == summary["vocabulary"]["sha256"], "Tokenizer data")
    require(fingerprint(CACHE / "internal-val.jsonl") == summary["internal"]["sha256"], "Internal data")
    require(fingerprint(COMBINED / "val.jsonl") == VAL_SHA, "Synthetic data")
    require(fingerprint(CACHE / "natural-train.jsonl") == summary["natural"]["sha256"], "Fit data")
    texts = [row[key] for row in vocab_rows.values() for key in ("prompt", "code")]
    vocab = Vocabulary.fit(texts, symbols=8)
    natural = read_jsonl(CACHE / "internal-val.jsonl")
    require(not natural.keys() & vocab_rows.keys(), "Tokenizer leakage")
    runs = {arm: check_run(arm, summary, vocab) for arm in ARMS}
    require(len({v["params"] for v in runs.values()}) == 1, "Parameter mismatch")
    require(len({fingerprint(RUNS / a / "architecture.sha256") for a in ARMS}) == 1, "Trainer changed")
    diagnostics = dict(max_target_tokens=max(lengths(vocab, r)[1] for r in natural.values()),
                       prompts_with_unknown_words=sum(
                           any(w.isalpha() and w not in vocab.ids for w in GROUPED.findall(r["prompt"]))
                           for r in natural.values()))
    return dict(exploratory=True, train_groups=summary["train_groups"], val_groups=summary["val_groups"],
                shared_vocab_fingerprint=summary["vocabulary"]["sha256"], runs=runs,
                combined=compare("combined", read_jsonl(COMBINED / "val.jsonl")),
                natural=compare("natural", natural), natural_diagnostics=diagnostics,
                training_fit_not_validation=compare("fit", read_jsonl(CACHE / "natural-train.jsonl")))


if __name__ == "__main__":
    report = json.dumps(summarize(), indent=2, sort_keys=True) + "\n"
    (CACHE.parent / "results.json").write_text(report)
    print(report, end="")
