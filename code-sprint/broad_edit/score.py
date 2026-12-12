"""Evaluate unchanged, greedy full-function generations on the frozen OCI edit dev set."""
from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import torch

from architecture.common import fingerprint
from architecture.generate import generate, load
from benchmark.evaluate import individual, read_jsonl
from benchmark.guard import prepare, Rejected
from .prepare import CACHE
from .wording import literal_baseline, semantic_variant

MODELS = ("stencil", "rotary")
RUNS = Path("broad_edit/runs")
BATCH = 24
CAP = 384


def tree(code):
    try:
        return ast.dump(prepare(code))
    except (Rejected, SyntaxError, TypeError, RecursionError, ValueError, OverflowError):
        return None


def stats(records):
    keys = ("passed", "exact", "ast_exact", "echo", "syntax_valid", "case_only")
    return dict(n=len(records), **{k: sum(row[k] for row in records) for k in keys})


def compare(tasks, predictions, vocab):
    if set(tasks) != set(predictions):
        raise ValueError("ID mismatch")
    by_family, by_source, by_token = defaultdict(list), defaultdict(list), defaultdict(list)
    records = []
    for record in individual(tasks, predictions):
        uid = record["id"]
        task = tasks[uid]
        code = predictions[uid]["code"]
        original, target = task["original"], task["code"]
        ast_exact = tree(code) == tree(target)
        echo = code.rstrip() == original.rstrip()
        if (record["passed"] and echo) or (ast_exact and not record["passed"]):
            raise ValueError("inconsistent guarded case result")
        record.update(ast_exact=ast_exact, echo=echo, case_only=record["passed"] and not ast_exact)
        records.append(record)
        by_source[task["source"]].append(record)
        by_family[task["family"]].append(record)
        fallback = any(3 <= i < 259 for i in vocab.encode(original))
        by_token["source_bytes" if fallback else "source_lexemes"].append(record)

    twins = [pair for pair in by_source.values() if len(pair) == 2]
    pair_stats = dict(n=len(twins), both_pass=sum(all(r["passed"] for r in p) for p in twins),
                      both_exact=sum(all(r["exact"] for r in p) for p in twins),
                      same_output=sum(len({predictions[r["id"]]["code"] for r in p}) == 1 for p in twins))
    counts = dict(overall=stats(records), twin_sources=pair_stats,
                  families={k: stats(v) for k, v in sorted(by_family.items())},
                  spelling={k: stats(v) for k, v in sorted(by_token.items())},
                  statuses=dict(sorted(Counter(r["status"] for r in records).items())))
    return counts, records


def measure(checkpoint, tasks, step, report, label):
    model, vocab, meta = load(checkpoint)
    vocab_hash = sha256(json.dumps(vocab.tokens).encode()).hexdigest()
    if meta["step"] != step or report.setdefault("vocab_sha256", vocab_hash) != vocab_hash:
        raise ValueError("checkpoint step or vocabulary differs")
    inputs = [dict(id=uid, prompt=task["prompt"]) for uid, task in tasks.items()]
    start = process_time()
    generated, info = generate(model, vocab, inputs, batch_size=BATCH, max_new_tokens=CAP)
    decode_cpu = process_time() - start
    predictions = {row["id"]: row for row in generated}
    start = process_time()
    counts, records = compare(tasks, predictions, vocab)
    check_cpu = process_time() - start
    output = checkpoint.parent / (label + ".jsonl")
    with output.open("w", encoding="utf-8") as file:
        for record in records:
            print(json.dumps(dict(record, code=predictions[record["id"]]["code"])), file=file)

    matched = {k: meta[k] for k in ("examples", "source_tokens", "target_tokens")}
    if report["exposure"].setdefault(str(step), matched) != matched:
        raise ValueError("example or token mismatch")
    result = dict(step=step, train_cpu_s=meta["train_cpu_sec"], val_nll=meta["val_nll"],
                  decode_cpu_s=round(decode_cpu, 5), verify_cpu_s=round(check_cpu, 5),
                  checkpoint_sha256=fingerprint(checkpoint), details_sha256=fingerprint(output),
                  **info, **counts)
    print(checkpoint.parent, label, result["overall"], result["twin_sources"], flush=True)
    return result, {r["id"] for r in records if r["passed"]}


def paired(a, b):
    return {"first_only": len(a - b), "second_only": len(b - a), "both": len(a & b)}


def run(seed):
    root = RUNS if seed == 17 else RUNS / f"seed-{seed}"
    manifest = json.loads((CACHE / "manifest.json").read_text())
    for name in ("train", "val", "paraphrase"):
        if fingerprint(CACHE / (name + ".jsonl")) != manifest[name]["sha256"]:
            raise ValueError("unexpected data")
    val, alt = [read_jsonl(CACHE / (n + ".jsonl")) for n in ("val", "paraphrase")]
    if val.keys() != alt.keys() or any(val[k]["prompt"] == alt[k]["prompt"]
            or val[k]["code"] != alt[k]["code"] or val[k]["cases"] != alt[k]["cases"]
            or val[k]["split"] != "val" or alt[k]["split"] != "val" for k in val):
        raise ValueError("unmatched paraphrases")
    semantic = semantic_variant(val)
    variants = {"val": val, "paraphrase": alt, "semantic": semantic}
    hand_coded = {name: sum(literal_baseline(r["prompt"]) == r["code"] for r in data.values())
                  for name, data in variants.items()}
    if any(hand_coded[name] != len(val) for name in ("val", "paraphrase")):
        raise ValueError("the two literal templates must uniquely specify a token replacement")
    control = {uid: dict(id=uid, code=r["original"]) for uid, r in val.items()}
    copy_pass = sum(r["passed"] for r in individual(val, control))
    if copy_pass:
        raise ValueError("unchanged baseline should never pass")
    report = dict(data=manifest, source_copy_pass=copy_pass, rule_exact=hand_coded, runs={}, exposure={},
                  decode=dict(batch=BATCH, max_new_tokens=CAP, greedy=True, threads=1))
    passed = {}
    for model in MODELS:
        folder = root / model
        config = json.loads((folder / "config.json").read_text())
        common = {k: v for k, v in config.items() if k not in ("model", "params", "out", "embedding", "recovery_engine_sha256")}
        if (config["model"] != model or config["seed"] != seed or config["steps"] != 1800
                or config["fingerprints"] != {s: manifest[s]["sha256"] for s in ("train", "val")}
                or common != report.setdefault("shared", common)):
            raise ValueError("mismatched run configuration")
        run = dict(params=config["params"], scores={})
        for step in (600, 1200, 1800):
            checkpoint = folder / ("last.pt" if step == 1800 else f"step-{step}.pt")
            label = f"val-{step}"
            run["scores"][label], passed[model, label] = measure(
                checkpoint, val, step, report, label)
        for variant in ("paraphrase", "semantic"):
            label = f"{variant}-1800"
            run["scores"][label], passed[model, label] = measure(
                folder / "last.pt", variants[variant], 1800, report, label)
            run[f"standard_vs_{variant}"] = paired(passed[model, "val-1800"], passed[model, label])
        report["runs"][model] = run
    report["stencil_vs_rotary"] = {label: paired(passed["stencil", label], passed["rotary", label])
                                    for label in report["runs"]["stencil"]["scores"]}
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.seed)
    path = Path(f"broad_edit/validation-{args.seed}.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
