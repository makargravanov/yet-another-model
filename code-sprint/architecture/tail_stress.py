"""Frozen position-stress diagnosis for the second-read ablation. Validation only."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.utils.rnn import pad_sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture import tail
from architecture.common import encode_source, fingerprint, rows
from architecture.generate import greedy, load
from architecture.lex import EOS, LEX_START, PAD
from benchmark.evaluate import individual, read_jsonl

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent / "combined/cache/val.jsonl"
TEXT = "Write the full function for the inputs.\n\n"
SHIFTS = {"clean": 0, "prefix32": 32, "prefix16": 16, "prefix128": 128, "suffix32": -32}
BATCH, CAP = 48, 192


def block(vocab):
    tokens = encode_source(vocab, TEXT, {})[1:-1]
    if len(tokens) != 16 or tokens.min().item() < LEX_START or vocab.decode(tokens.tolist()) != TEXT:
        raise ValueError("The fixed block must be 16 known lexical tokens")
    return tokens


def shift(original, filler, tokens):
    """Keep the original slot assignment and both sequence boundaries."""
    if abs(tokens) % len(filler):
        raise ValueError("Only whole neutral blocks are allowed")
    if tokens == 0:
        return original
    cut = 1 if tokens > 0 else -1
    return torch.cat((original[:cut], filler.repeat(abs(tokens) // len(filler)), original[cut:]))


def decode(model, vocab, inputs, delta):
    filler = block(vocab)
    preds, n, capped = {}, 0, 0
    start = time.process_time()
    for i in range(0, len(inputs), BATCH):
        batch = inputs[i:i + BATCH]
        bindings = [vocab.bindings(prompt) for _, prompt in batch]
        chunks = [shift(encode_source(vocab, prompt, b), filler, delta)
                  for (_, prompt), b in zip(batch, bindings)]
        source = pad_sequence(chunks, batch_first=True, padding_value=PAD)
        if source.size(1) > 2048:
            raise ValueError("Source length outside the paired budget")
        ids = greedy(model, source, CAP)
        for (uid, _), b, seq in zip(batch, bindings, ids):
            n += seq.index(EOS) + 1 if EOS in seq else len(seq)
            capped += int(EOS not in seq)
            preds[uid] = {"id": uid, "code": vocab.decode(seq, b)}
    return preds, dict(generated_tokens=n, capped=capped, cpu_sec=round(time.process_time()-start, 4))


def counts(scores):
    return dict(n=len(scores), passed=sum(s["passed"] for s in scores),
                exact=sum(s["exact"] for s in scores), syntax=sum(s["syntax_valid"] for s in scores))


def paired(previous, current):
    if previous.keys() != current.keys():
        raise ValueError("Paired IDs differ")
    return dict(gained=sum(s["passed"] and not previous[k]["passed"] for k, s in current.items()),
                lost=sum(previous[k]["passed"] and not s["passed"] for k, s in current.items()),
                same_bytes=sum(s["code"] == previous[k]["code"] for k, s in current.items()))


def score(tasks, predictions, stats, path):
    results = {s["id"]: dict(s, code=predictions[s["id"]]["code"],
                             suite=tasks[s["id"]]["suite"]) for s in individual(tasks, predictions)}
    with path.open("w", encoding="utf-8") as file:
        for record in results.values():
            print(json.dumps(record), file=file)
    metrics = dict(**counts(results.values()), **stats, local_details_sha256=fingerprint(path))
    for suite in ("synthesis", "control_flow"):
        subset = [s for s in results.values() if s["suite"] == suite]
        metrics[suite] = counts(subset)
        metrics[suite]["wording"] = counts([s for s in subset if "wording" in s["challenge"]])
    return results, metrics


def check_run(folder, kind, seed, settings):
    config = json.loads((folder / "config.json").read_text())
    expected = dict(settings, model=kind, seed=seed, params=532966, address_loss=0.0)
    if any(config[k] != v for k, v in expected.items()) or config.get("arg_slots", 0):
        raise ValueError("Run does not match the fixed protocol")
    step = rows(folder / "events.jsonl")[-1]
    metrics = json.loads((folder / "val.jsonl.metrics.json").read_text())
    weights = folder / "last.pt"
    required = dict(input_sha256=settings["fingerprints"]["val"], step=1800, batch=BATCH,
                    threads=1, max_new_tokens=CAP, checkpoint_sha256=fingerprint(weights))
    if step["step"] != 1800 or any(metrics[k] != v for k, v in required.items()):
        raise ValueError("Unmatched final checkpoint or clean generation settings")
    with tail.factories():
        model, vocab, meta = load(weights)
    if meta["step"] != 1800:
        raise ValueError("Not the final checkpoint")
    info = {k: step[k] for k in ("train_cpu_sec", "examples", "target_tokens", "source_tokens")}
    return model, vocab, dict(**info, checkpoint_sha256=required["checkpoint_sha256"])


def run(seed, baseline, candidate, out, local):
    torch.set_num_threads(1)
    settings = json.loads((HERE / "stencil_plan.json").read_text())["settings"]
    if fingerprint(VALIDATION) != settings["fingerprints"]["val"]:
        raise ValueError("Unexpected validation data")
    tasks = {i: row for i, row in read_jsonl(VALIDATION).items() if row["suite"] != "repair"}
    if len(tasks) != 768 or any(row["split"] != "val" for row in tasks.values()):
        raise ValueError("Expected 768 non-repair validation prompts")
    inputs = [(uid, row["prompt"]) for uid, row in tasks.items()]
    local.mkdir(parents=True, exist_ok=True)
    report = dict(seed=seed, settings=settings, batch=BATCH, cap=CAP, shifts=SHIFTS,
                  plan_sha256=fingerprint(HERE / "TAIL_PLAN.md"))
    details, previous_vocab = {}, None
    for kind, folder in (("stencil", baseline), (tail.MODEL, candidate)):
        model, vocab, info = check_run(folder, kind, seed, settings)
        if previous_vocab is not None and vocab.tokens != previous_vocab:
            raise ValueError("Vocabularies differ")
        previous_vocab = vocab.tokens
        report[kind] = dict(info, variants={})
        original = read_jsonl(folder / "val.jsonl")
        details[kind] = {}
        for variant, delta in SHIFTS.items():
            preds, timing = decode(model, vocab, inputs, delta)
            if variant == "clean" and any(v != original[k] for k, v in preds.items()):
                raise ValueError("Clean decoding did not reproduce the original 768 answers")
            records, metrics = score(tasks, preds, timing, local / f"{kind}-{seed}-{variant}.jsonl")
            details[kind][variant] = records
            metrics["vs_clean"] = paired(details[kind]["clean"], records)
            if kind == tail.MODEL:
                metrics["vs_stencil"] = paired(details["stencil"][variant], records)
            report[kind]["variants"][variant] = metrics
            print(seed, kind, variant, metrics["passed"], timing, flush=True)
    for k in ("examples", "target_tokens", "source_tokens"):
        if report["stencil"][k] != report[tail.MODEL][k]:
            raise ValueError(f"Different budget: {k}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(17, 83), required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--local", type=Path, default=HERE / "runs/tail-stress")
    run(**vars(p.parse_args()))

