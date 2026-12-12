"""Validation-only ablations of the buggy implementation in paired mixed tasks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch
from torch.nn.utils.rnn import pad_sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import encode_prompt, fingerprint
from architecture.generate import greedy, load
from architecture.lex import GROUPED
from benchmark.evaluate import evaluate, read_jsonl


def pairs(tasks):
    """Match by ID and verify original cases, references and source prefixes."""
    for key, row in tasks.items():
        if row.get("suite") != "repair":
            continue
        counterpart = "synthesis/" + key.rsplit("/", 1)[-1]
        synth = tasks[counterpart]
        if any(synth[field] != row[field] for field in ("cases", "code", "entry_point")):
            raise ValueError(f"{key}: unmatched reference or test cases")
        if not row["prompt"].startswith(synth["prompt"] + "\n"):
            raise ValueError(f"{key}: task description mismatch")
        yield key, counterpart


def variants(vocab, prompt):
    """Only unmodified prompt text influences these interventions, never labels."""
    head, sep, body = prompt.partition("\ndef ")
    if not sep:
        raise ValueError("No buggy function")
    head += "\n"
    body = ("def " + body).splitlines(keepends=True)
    if len(body) < 4 or not body[-1].strip().startswith("return "):
        raise ValueError("Expected simple pipeline code")
    reversed_code = "".join([body[0], *reversed(body[1:-1]), body[-1]])
    original_map = vocab.bindings(prompt)
    original = encode_prompt(vocab, prompt, original_map)
    native = vocab.bindings(head)
    # Restrict pinned decoding to numeric spellings still present in the text.
    visible = set(GROUPED.findall(head))
    pinned = {word: slot for word, slot in original_map.items() if word in visible}
    short = encode_prompt(vocab, head, pinned)
    reversed_ids = encode_prompt(vocab, head + reversed_code, original_map)
    if Counter(reversed_ids.tolist()) != Counter(original.tolist()):
        raise ValueError("Reversal changed token inventory")
    # Out-of-distribution ID-level corruption, not a natural text prompt.
    masked = original.clone()
    masked[len(short) - 1:-1] = vocab.ids[" "]
    return {
        "request_only": (encode_prompt(vocab, head, native), native),
        "request_pinned": (short, pinned),
        "blank_pinned": (masked, pinned),
        "reverse_pinned": (reversed_ids, original_map),
    }, not torch.equal(reversed_ids, original)


def predict(model, vocab, inputs, mode):
    codes = {}
    for start in range(0, len(inputs), 48):
        part = inputs[start:start + 48]
        x = pad_sequence([options[mode][0] for _, options in part], batch_first=True)
        for (key, options), ids in zip(part, greedy(model, x, max_new_tokens=192)):
            codes[key] = vocab.decode(ids, options[mode][1])
    return codes


def result(code, row):
    return {"code": code, **evaluate(code, row["cases"], row["entry_point"])}


def summarize(records, variant):
    paired = [(r["outputs"]["original"], r["outputs"][variant]) for r in records]
    return dict(n=len(paired), passed=sum(b["passed"] for _, b in paired),
                identical=sum(a["code"] == b["code"] for a, b in paired),
                identical_pass=sum(a["code"] == b["code"] and a["passed"] for a, b in paired),
                both_pass=sum(a["passed"] and b["passed"] for a, b in paired),
                gained=sum(not a["passed"] and b["passed"] for a, b in paired),
                lost=sum(a["passed"] and not b["passed"] for a, b in paired))


def check(run, tasks, val_digest, cache):
    config = json.loads((run / "config.json").read_text())
    if config["fingerprints"]["val"] != val_digest:
        raise ValueError(f"{run}: not this validation split")
    model, vocab, meta = load(run / "last.pt")
    if getattr(vocab, "arg_slots", 0):
        raise ValueError("This numeric-slot diagnostic does not support argument aliases")
    native = read_jsonl(run / "val.jsonl")
    stored = read_jsonl(run / "val.details.jsonl")
    gen = json.loads((run / "val.jsonl.metrics.json").read_text())
    digest = fingerprint(run / "last.pt")
    if (meta["step"] != config["steps"] or gen["checkpoint_sha256"] != digest or
            gen["batch"] != 48 or gen["max_new_tokens"] != 192):
        raise ValueError(f"{run}: not the final paired generation config")
    matched = list(pairs(tasks))
    inputs, changed = [], {}
    for key, _ in matched:
        options, changed[key] = variants(vocab, tasks[key]["prompt"])
        inputs.append((key, options))
    generated = {mode: predict(model, vocab, inputs, mode) for mode in inputs[0][1]}
    records = []
    for key, synth in matched:
        row = tasks[key]
        outputs = {"original": result(native[key]["code"], row),
                   "synthesis": result(native[synth]["code"], row)}
        for name, source in (("original", key), ("synthesis", synth)):
            if outputs[name]["passed"] != stored[source]["passed"]:
                raise ValueError(f"{key}: stored {name} outcome mismatch")
        for mode, predictions in generated.items():
            outputs[mode] = result(predictions[key], row)
        records.append(dict(id=key, synthesis_id=synth, challenge=row["challenge"],
                            reversed_changed=changed[key], outputs=outputs))
    path = cache / f"{run.name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    summary = {k: summarize(records, k) for k in records[0]["outputs"]}
    summary["reverse_changed_only"] = summarize(
        [r for r in records if r["reversed_changed"]], "reverse_pinned")
    return dict(model=config["model"], seed=config["seed"], step=meta["step"], symbols=vocab.symbols,
                checkpoint_sha256=digest, records_sha256=fingerprint(path), variants=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(__file__).parent / "runs" / "repair-probe")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    tasks = read_jsonl(args.val)
    if any(row["split"] != "val" for row in tasks.values()):
        raise ValueError("Validation only")
    report = dict(split="mixed validation, not test", val_sha256=fingerprint(args.val), runs={})
    for run in args.runs:
        summary = check(run, tasks, report["val_sha256"], args.cache)
        report["runs"][run.name] = summary
        print(run.name, {k: v["passed"] for k, v in summary["variants"].items()}, flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
