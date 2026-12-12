"""Fingerprint all completed models, then run fixed guarded evaluations."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import time

import torch

from architecture.common import fingerprint
from architecture.generate import generate, load
from benchmark.evaluate import individual, read_jsonl
from pipeline_dsl.compile_plan import decode


BASE = Path("pipeline_dsl")
INP = Path("benchmark/data")
MODELS = [f"{arch}-{fmt}-{seed}" for arch in ("stencil", "rotary")
          for fmt in ("python", "dsl") for seed in (17, 83)]


def frozen():
    sources = json.loads((BASE/"frozen-data.json").read_text())
    checkpoints = {}
    for key in MODELS:
        arch, fmt, seed = key.split("-")
        root = BASE/"runs"/key
        cfg = json.loads((root/"config.json").read_text())
        common = dict(model=arch, seed=int(seed), width=128, steps=1200,
                      symbols=8, batch=24, threads=1)
        if any(cfg[k] != v for k,v in common.items()):
            raise ValueError(f"{key}: changed recipe")
        exp = sources["original"]["splits"] if fmt == "python" else {
            s: sources["datasets"][f"dsl-{s}"] for s in ("train","val")}
        pins = {s: exp[s]["sha256"] for s in ("train","val")}
        pins["vocab_train"] = sources["vocabulary"]["sha256"]
        if cfg["fingerprints"] != pins:
            raise ValueError(f"{key}: changed inputs")
        checkpoints[key] = fingerprint(root/"last.pt")
    return dict(checkpoints=checkpoints, data=fingerprint(BASE/"frozen-data.json"),
                scorer=fingerprint(BASE/"score.py"), compiler=fingerprint(BASE/"compile_plan.py"),
                max_new_tokens=192, batch=48)


def measure(checkpoint, task, use_dsl):
    model, vocab, meta = load(checkpoint)
    if meta["step"] != 1200:
        raise ValueError("Incomplete checkpoint")
    start = time.process_time()
    visible = [{"id": uid, "prompt": r["prompt"]} for uid, r in task.items()]
    raw, tokens = generate(model, vocab, visible)
    cpu = time.process_time() - start
    begin = time.process_time()
    outputs = {r["id"]: dict(r, code=decode(r["code"]) if use_dsl else r["code"]) for r in raw}
    compiler_cpu = time.process_time() - begin
    detail = list(individual(task, outputs))
    by = {}
    for row in detail:
        family, challenge = row["family"],row["challenge"]
        k = by.setdefault(f"{family}/{challenge}", [0,0])
        k[0] += row["passed"]
        k[1] += 1
    return dict(passed=sum(r["passed"] for r in detail), n=len(detail), by_challenge=by,
                statuses=Counter(r["status"] for r in detail), cpu_sec=round(cpu,4),
                compiler_cpu_sec=round(compiler_cpu,4), **tokens)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "score"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    definition = frozen()
    path = BASE/"frozen-models.json"
    if args.mode == "freeze":
        if path.exists():
            raise ValueError("Already frozen")
        path.write_text(json.dumps(definition, indent=2)+"\n")
        return
    if definition != json.loads(path.read_text()):
        raise ValueError("Checkpoint or recipe changed")
    source = json.loads((BASE/"frozen-data.json").read_text())["original"]["splits"]
    tasks = {}
    for split in ("val","test"):
        p = INP/f"{split}.jsonl"
        if fingerprint(p) != source[split]["sha256"]:
            raise ValueError(f"Changed evaluation inputs {split}")
        tasks[split] = read_jsonl(p)
    result = dict(definition, cohorts={})
    for key in MODELS:
        root = BASE/"runs"/key
        config = json.loads((root/"config.json").read_text())
        final = json.loads((root/"events.jsonl").read_text().splitlines()[-1])
        fields = ("train_cpu_sec","examples","target_tokens","source_tokens")
        row = dict(parameters=config["params"], exposure={k: final[k] for k in fields},
                   **{split: measure(root/"last.pt", task, "-dsl-" in key) for split, task in tasks.items()})
        print(key, row["val"]["passed"], row["test"]["passed"], flush=True)
        result["cohorts"][key] = row
    (BASE/"validation.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
