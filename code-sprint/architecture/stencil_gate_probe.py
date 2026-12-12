"""Frozen width-96 gate study; all predictions from validation prompts only."""
import argparse
import json
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture import anchor_eval as task
from architecture import stencil_gate as gate
from architecture.common import fingerprint, rows
from architecture.tail_stress import paired, score
from benchmark.evaluate import read_jsonl

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
DATA = LAB / "benchmark/data"
VARIANTS = ("clean", "mid32", "prefix32", "familiar", "order")


def load_run(folder, kind, seed):
    config = json.loads((folder / "config.json").read_text())
    required = dict(model=kind, width=96, seed=seed, steps=1200, batch=24, lr=0.002, dropout=0,
                    symbols=8, init="random", presteps=0, arg_slots=0, move_header=0, byte_rate=0,
                    address_loss=0, threads=1)
    if any(config.get(k, 0) != v for k, v in required.items()) or config.get("tokenizer", "lexical") != "lexical":
        raise ValueError(f"{folder} settings differ")
    digests = {k: fingerprint(DATA / f"{k}.jsonl") for k in ("train", "val")}
    if digests != config["fingerprints"] or any(v not in (HERE/"GATE_PLAN.md").read_text()
                                               for v in digests.values()):
        raise ValueError(f"{folder}: data differ from study plan")
    checkpoint = folder / "last.pt"
    model, vocab, state = gate.load(checkpoint)
    event = rows(folder / "events.jsonl")[-1]
    if state["step"] != 1200 or event["step"] != 1200 or len(vocab.tokens) != 413:
        raise ValueError("Unexpected checkpoint")
    info = {k:event[k] for k in ("examples", "target_tokens", "source_tokens", "train_cpu_sec") if k in event}
    return model, vocab, dict(**info, params=config["params"], checkpoint_sha256=fingerprint(checkpoint))


def groups():
    base = read_jsonl(DATA / "val.jsonl")
    tasks = {}
    for variant in VARIANTS:
        data = base
        if variant in ("familiar", "order"):
            data = read_jsonl(LAB / f"benchmark/wording-data/cache/{variant}.jsonl")
            if len(data) != 96 or any(base[i]["cases"] != t["cases"] for i, t in data.items()):
                raise ValueError("Unmatched control")
        if any(t["split"] != "val" for t in data.values()):
            raise ValueError("Validation only")
        tasks[variant] = {i:dict(t, suite="synthesis") for i, t in data.items()}
    return tasks


def observe(model, vocab, inputs, current, expected_tokens, tasks, path):
    """Measure actual free-running gate usage outside the main timing interval."""
    model.observe = []
    replay, _, _ = task.predict(model, vocab, inputs)
    values = torch.cat(model.observe)
    model.observe = None
    if values.numel() != expected_tokens or any(replay[k]["code"] != r["code"] for k, r in current.items()):
        raise ValueError("Gate replay failed")
    info = dict(active=values.numel(), mean=float(values.mean()),
                below_01=int((values < 0.1).sum()), above_09=int((values > 0.9).sum()))
    try:
        for forced in (0, 1):
            model.force = forced
            preds, _, timing = task.predict(model, vocab, inputs)
            records, metrics = score(tasks, preds, timing, path.with_suffix(f".force-{forced}.jsonl"))
            info[f"forced_{forced}"] = dict(passed=metrics["passed"], exact=metrics["exact"],
                                             vs_learned=paired(current, records))
    finally:
        model.force = None
    return info


def evaluate(kind, seed, folder, data, local):
    model, vocab, info = load_run(folder, kind, seed)
    info["variants"] = {}
    outputs = {}
    for variant, tasks in data.items():
        inputs = task.make_inputs(vocab, tasks, variant)
        predictions, _, timing = task.predict(model, vocab, inputs)
        if variant == "clean" and kind != gate.MODEL:
            if predictions != read_jsonl(folder / "val.jsonl"):
                raise ValueError(f"{kind}: clean replay failed")
        path = local / f"{kind}-{seed}-{variant}.jsonl"
        verdicts, measures = score(tasks, predictions, timing, path)
        if kind == gate.MODEL and variant in ("clean", "mid32"):
            measures["gate"] = observe(model, vocab, inputs, verdicts,
                                       timing["generated_tokens"], tasks, path)
        print(seed, kind, variant, measures["passed"], flush=True)
        outputs[variant] = verdicts
        info["variants"][variant] = measures
    return info, vocab.tokens, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(17, 83), required=True)
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    local = args.runs / "gate-details"
    local.mkdir(parents=True, exist_ok=True)
    data = groups()
    results, baseline, tokens = {}, None, None
    for kind in ("stencil", gate.MODEL, "rotary", "rclock"):
        directory = args.runs / f"symbols-{kind}-{args.seed}"
        info, vocab, outputs = evaluate(kind, args.seed, directory, data, local)
        if baseline is None:
            baseline, tokens = outputs, vocab
        else:
            reference = results["stencil"]
            for key in ("examples", "target_tokens", "source_tokens"):
                # The older rotary pilot predates source token logging.
                if (key in info or kind != "rotary") and info.get(key) != reference[key]:
                    raise ValueError(f"{kind}: budget differs: {key}")
            if tokens != vocab:
                raise ValueError(f"{kind}: vocabulary differs")
            for variant in VARIANTS:
                info["variants"][variant]["vs_stencil"] = paired(baseline[variant], outputs[variant])
        results[kind] = info
    delta = {v: results[gate.MODEL]["variants"][v]["passed"] -
                results["stencil"]["variants"][v]["passed"] for v in VARIANTS}
    report = dict(seed=args.seed, plan_sha256=fingerprint(HERE / "GATE_PLAN.md"),
                  split="pipeline validation", models=results, delta_vs_stencil=delta,
                  meets_seed_threshold=(delta["mid32"] >= 20 and delta["clean"] >= -10))
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

