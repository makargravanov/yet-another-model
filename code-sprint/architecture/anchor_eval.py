"""No-training validation-only comparison of inferred clock offsets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
import time

import torch
from torch.nn.utils.rnn import pad_sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture import anchor, tail, tail_stress as stress
from architecture.common import encode_source, fingerprint, rows
from architecture.generate import greedy, load
from architecture.lex import EOS, LEX_START, PAD
from benchmark.evaluate import read_jsonl

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
RUN = HERE / "runs"
WORDS = ("Write the result.", "Return the result.", "Write and return.", "Implement and return.")
UNKNOWN = "Please provide a complete Python function.\n\n"
VARIANTS = ("clean", "prefix32", "prefix16", "prefix128", "suffix32", "mid32", "unfamiliar")


def perturb(prompt, variant):
    if variant in ("clean", "familiar", "order"):
        return prompt
    if variant == "unfamiliar":
        return UNKNOWN + prompt
    if variant == "fixed32":
        return stress.TEXT*2 + prompt
    rng = random.Random(sha256(("signature-anchor-v1:" + prompt).encode()).digest())
    length = int(re.search(r"\d+", variant).group())
    piece = "".join(rng.choice(WORDS) + "\n\n" for _ in range(length // 8))
    if variant.startswith("prefix"):
        return piece + prompt
    if variant == "suffix32":
        return prompt + piece
    if variant == "mid32":
        boundary = re.search(r"[.:] +", prompt)
        if not boundary:
            raise ValueError("No first instruction boundary")
        i = boundary.end()
        return prompt[:i] + piece + prompt[i:]
    raise ValueError(variant)


def make_inputs(vocab, tasks, variant):
    inputs = []
    for uid, task in tasks.items():
        text = task["prompt"]
        changed = perturb(text, variant)
        n = len(vocab.encode_source(changed, vocab.bindings(changed)))
        original = len(vocab.encode_source(text, vocab.bindings(text)))
        if expected := re.search(r"\d+", variant):
            if n - original != int(expected.group()):
                raise ValueError(f"{variant}: source shift is {n - original}")
        inputs.append((uid, changed))
    return inputs


def predict(base, vocab, inputs, center=None, wrapper=anchor.Anchored):
    predictions, offsets = {}, {}
    total = generated = capped = recognized = active = 0
    start = time.process_time()
    for start_id in range(0, len(inputs), stress.BATCH):
        batch = inputs[start_id:start_id + stress.BATCH]
        bindings = [vocab.bindings(prompt) for _, prompt in batch]
        chunks = [encode_source(vocab, prompt, b) for (_,prompt),b in zip(batch, bindings)]
        total += sum(map(len, chunks))
        source = pad_sequence(chunks, batch_first=True, padding_value=PAD)
        if source.size(1) > 2048:
            raise ValueError("Prompt exceeds paired budget")
        model = base
        if center is not None:
            values = []
            for (uid, prompt), chunk in zip(batch, chunks):
                d = anchor.displacement(vocab, prompt, chunk.tolist(), center)
                offsets[uid] = d
                recognized += int(d is not None)
                active += int(bool(d))
                values.append(d or 0)
            model = wrapper(base, values)
        generated_ids = greedy(model, source, stress.CAP)
        for (uid, _), b, seq in zip(batch, bindings, generated_ids):
            capped += int(EOS not in seq)
            generated += seq.index(EOS)+1 if EOS in seq else len(seq)
            predictions[uid] = {"id": uid, "code": vocab.decode(seq, b)}
    stats = dict(source_tokens=total, generated_tokens=generated, capped=capped,
                 cpu_sec=round(time.process_time()-start, 4))
    if center is not None:
        stats.update(recognized=recognized, anchored=active)
    return predictions, offsets, stats


def compare(model, vocab, tasks, variant, center, clean, output, wrapper):
    inputs = make_inputs(vocab, tasks, variant)
    metrics, records = {}, {}
    for name, position in (("original", None), ("anchor", center)):
        predictions, offsets, timing = predict(model, vocab, inputs, position, wrapper)
        if variant == "clean" and name == "original" and any(v != clean[i] for i,v in predictions.items()):
            raise ValueError("Unmodified clean decoding diverged from frozen predictions")
        path = output / f"{variant}-{name}.jsonl"
        verdicts, measures = stress.score(tasks, predictions, timing, path)
        records[name], metrics[name] = verdicts, measures
        if name == "anchor":
            for uid, delta in offsets.items():
                if not delta and verdicts[uid]["code"] != records["original"][uid]["code"]:
                    raise ValueError("A zero-offset row changed")
            (output / f"{variant}-offsets.json").write_text(json.dumps(offsets) + "\n")
    metrics["paired"] = stress.paired(records["original"], records["anchor"])
    return metrics


def checked_state(folder, seed, model_name, width):
    config = json.loads((folder / "config.json").read_text())
    steps = 1200 if width == 96 else 1800
    for k,v in dict(model=model_name, width=width, seed=seed, steps=steps, symbols=8,
                    init="random", presteps=0, move_header=0, byte_rate=0).items():
        if config.get(k, 0) != v or config.get("arg_slots", 0):
            raise ValueError(f"Unexpected checkpoint setting: {k}")
    data = LAB / ("benchmark/data" if width == 96 else "combined/cache")
    digests = {k:fingerprint(data / f"{k}.jsonl") for k in ("train", "val")}
    if digests != config["fingerprints"]:
        raise ValueError("Data differ from frozen run")
    checkpoint = folder / "last.pt"
    meta = json.loads((folder / "val.jsonl.metrics.json").read_text())
    if meta["checkpoint_sha256"] != fingerprint(checkpoint) or meta["input_sha256"] != digests["val"]:
        raise ValueError("Checkpoint or validation fingerprint mismatch")
    with tail.factories():
        model, vocab, state = load(checkpoint)
    if state["step"] != steps:
        raise ValueError("Not the final checkpoint")
    for fragment in WORDS:
        ids = vocab.encode(fragment + "\n\n")
        if len(ids) != 8 or min(ids) < LEX_START:
            raise ValueError("Randomized blocks must contain eight known tokens")
    return model, vocab, meta, data, digests


def run_one(seed, folder, kind, width, local, wrapper=anchor.Anchored):
    model, vocab, meta, data, digests = checked_state(folder, seed, kind, width)
    center, histogram = anchor.calibrate(vocab, (r["prompt"] for r in rows(data / "train.jsonl")))
    tasks = {i:dict(r, suite=r.get("suite", "synthesis"))
             for i,r in read_jsonl(data / "val.jsonl").items() if r.get("suite") != "repair"}
    if len(tasks) != (384 if width == 96 else 768) or any(t["split"] != "val" for t in tasks.values()):
        raise ValueError("Unexpected validation tasks")
    clean = read_jsonl(folder / "val.jsonl")
    info = dict(kind=kind, width=width, seed=seed, center=center, train_position_counts=histogram,
                checkpoint_sha256=meta["checkpoint_sha256"], data=digests, variants={})
    output = local / f"{kind}-{width}-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS + (("fixed32",) if width == 128 else ()) + ("familiar", "order"):
        group = tasks
        if variant in ("familiar", "order"):
            subset = LAB / f"benchmark/wording-data/cache/{variant}.jsonl"
            group = {i:dict(r, suite="synthesis") for i,r in read_jsonl(subset).items()}
            if len(group) != 96 or any(r["split"] != "val" for r in group.values()):
                raise ValueError("Expected wording validation subset")
            for uid, task in group.items():
                source = tasks[uid if width == 96 else "synthesis/"+uid]
                if task["cases"] != source["cases"] or task["code"] != source["code"]:
                    raise ValueError("A paired wording task changed its reference")
            digests[variant] = fingerprint(subset)
        metrics = compare(model, vocab, group, variant, center, clean, output, wrapper)
        info["variants"][variant] = metrics
        print(seed, kind, width, variant, metrics["original"]["passed"], metrics["anchor"]["passed"],
              metrics["anchor"]["anchored"], flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(17, 83), required=True)
    parser.add_argument("--mixed", type=Path, required=True)
    parser.add_argument("--tail", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", type=Path, default=RUN/"signature-anchor")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = dict(plan_sha256=fingerprint(HERE / "ANCHOR_PLAN.md"), batch=stress.BATCH, cap=stress.CAP,
                  split="validation only", seed=args.seed, settings={})
    for folder, kind, width in ((args.pilot, "stencil", 96), (args.mixed, "stencil", 128),
                                (args.tail, tail.MODEL, 128)):
        info = run_one(args.seed, folder, kind, width, args.local)
        report["settings"][f"{kind}-{width}"] = info
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

