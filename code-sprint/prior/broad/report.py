"""Pair frozen broad/MBPP development outcomes by task, restricted to these two splits."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from architecture.common import fingerprint
from architecture.lex import Vocabulary
from benchmark.evaluate import read_jsonl
from .audit import BASELINE, STUDY

VAL = {"broad-val": Path("broad_mix/cache/broad-val.jsonl"),
       "mbpp-val": Path("benchmark/cache/mbpp/val.jsonl")}


def load(path):
    return json.loads(path.read_text())


def subset(entries, ids):
    records = [entries[i] for i in ids]
    return dict(n=len(records), passed=sum(r["passed"] for r in records),
                exact=sum(r["exact"] for r in records), valid=sum(r["syntax_valid"] for r in records),
                supported=sum(r["supported"] for r in records),
                case_only=sum(r["passed"] and not r["exact"] for r in records),
                statuses=dict(sorted(Counter(r["status"] for r in records).items())))


def report(modes):
    torch.set_num_threads(1)
    coverage = load(Path("prior/broad/coverage.json"))
    sources = {link["word"] for link in coverage["details"]}
    output = {"runs": {}, "paired": {}}
    pass_sets = {}
    tasks = {name: read_jsonl(path) for name, path in VAL.items()}
    for name, entries in tasks.items():
        if not entries or any(r["split"] != "val" for r in entries.values()):
            raise ValueError(f"{name}: validation only")
    for mode in modes:
        folder = BASELINE if mode == "random" else STUDY / mode
        model = folder / "last.pt"
        state = torch.load(model, map_location="cpu", weights_only=True)
        config = state["config"]
        meta = state["meta"]
        common = {k: v for k, v in config.items() if k not in ("out", "init", "init_stats")}
        # The primary runs predate the optional hybrid tokenizer. The only
        # tokenizer then was lexical. Reject hybrid; also check vocabulary hash.
        common.setdefault("tokenizer", "lexical")
        if (common["tokenizer"] != "lexical" or config["init"] != mode
                or output.setdefault("shared", common) != common):
            raise ValueError("unmatched training condition")
        if any(config["fingerprints"][k] != v for k, v in coverage["fingerprints"].items()):
            raise ValueError("training files differ from audit")
        if mode != "random" and config["init_stats"]["changed"] != coverage["source_types"]:
            raise ValueError("unexpected rotation count")
        exposure = {k: meta[k] for k in ("step", "examples", "source_tokens", "target_tokens")}
        if exposure["step"] != 1800 or exposure != output.setdefault("budget", exposure):
            raise ValueError("expected matched training budget")
        digest = hashlib.sha256(json.dumps(state["tokens"]).encode()).hexdigest()
        if digest != output.setdefault("vocabulary", digest):
            raise ValueError("expected identical vocabulary")
        vocab = Vocabulary(state["tokens"], config["symbols"], config["arg_slots"])
        affected = {vocab.ids[w] for w in sources}
        run = dict(init=config["init_stats"], train_cpu_s=meta["train_cpu_sec"],
                   broad_val_nll=meta["val_nll"], checkpoint=fingerprint(model))
        for name, examples in tasks.items():
            ids = set(examples)
            scores = read_jsonl(folder / (name + ".details.jsonl"))
            gen = load(folder / (name + ".jsonl.metrics.json"))
            if (set(scores) != ids or gen["checkpoint_sha256"] != run["checkpoint"]
                    or gen["input_sha256"] != fingerprint(VAL[name])):
                raise ValueError("unexpected task IDs or generation inputs")
            def touches(row):
                prompt = row["prompt"]
                tokens = vocab.encode_source(prompt, vocab.bindings(prompt))
                return not affected.isdisjoint(tokens)
            seen = {key for key, row in examples.items() if touches(row)}
            run[name] = dict(all=subset(scores, ids), touched=subset(scores, seen),
                             untouched=subset(scores, ids - seen), generation=gen,
                             predictions=fingerprint(folder / (name + ".jsonl")))
            pass_sets[name, mode] = {i for i in ids if scores[i]["passed"]}
        output["runs"][mode] = run
    for name in tasks:
        direction = {}
        for control in modes:
            if control == "lexical":
                continue
            a, b = pass_sets[name, "lexical"], pass_sets[name, control]
            direction["lexical_vs_" + control] = {"wins": sorted(a - b), "losses": sorted(b - a),
                                                  "both": sorted(a & b)}
        output["paired"][name] = direction
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--shuffled", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("prior/broad/validation.json"))
    args = parser.parse_args()
    modes = ["random", "lexical"] + (["shuffled"] if args.shuffled else [])
    metrics = report(modes)
    args.out.write_text(json.dumps(metrics, indent=2) + "\n")
    for name, run in metrics["runs"].items():
        print(name, run["train_cpu_s"], run["init"], run["broad_val_nll"],
              {key: run[key]["all"] for key in VAL})
    print(metrics["paired"])
