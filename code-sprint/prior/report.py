"""Greedy validation-only comparison at identical optimizer checkpoints.

Run from the lab root. Read only locally trained, trusted checkpoints.
Results are counts; 'passed' requires every hidden case for that task.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import process_time

import torch

from architecture.common import fingerprint
from architecture.generate import load, generate
from benchmark.evaluate import individual, read_jsonl


def checkpoint_dir(root, model, mode, seed, pilot_controls):
    if mode == "random" and pilot_controls:
        if model in {"clock", "rotary"}:
            return pilot_controls / f"strong-{model}-{seed}"
        if seed == 17:
            return pilot_controls / f"pilot-{model}"
    return root / f"pilot-{model}-{mode}-{seed}"


def score(path, step, tasks, prompts, output=None):
    """No tests, code, labels or difficulty metadata are passed to generate."""
    model, vocab, meta = load(path)
    if meta["step"] != step:
        raise ValueError(f"{path}: expected checkpoint {step}, got {meta['step']}")
    start = process_time()
    predictions, stats = generate(model, vocab, prompts, batch_size=48, max_new_tokens=192)
    gen_cpu = process_time() - start
    outputs = {p["id"]: p for p in predictions}
    start = process_time()
    results = list(individual(tasks, outputs))
    eval_cpu = process_time() - start
    if output:
        output.parent.mkdir(exist_ok=True, parents=True)
        with output.open("w", encoding="utf-8") as file:
            for r in results:
                record = dict(r, code=outputs[r["id"]]["code"])
                print(json.dumps(record), file=file)
    successes = Counter(r["challenge"] for r in results if r["passed"])
    exact = Counter(r["challenge"] for r in results if r["exact"])
    groups = sorted({r["challenge"] for r in results})
    return {
        "step": step,
        "examples": meta["examples"],
        "train_tokens": meta["target_tokens"],
        "train_cpu_s": meta["train_cpu_sec"],
        "gen_cpu_s": round(gen_cpu, 5),
        "check_cpu_s": round(eval_cpu, 5),
        "val_nll": round(meta["val_nll"], 6),
        "passed": sum(r["passed"] for r in results),
        "exact": sum(r["exact"] for r in results),
        "valid": sum(r["syntax_valid"] for r in results),
        "passes_by_challenge": {group: successes[group] for group in groups},
        "exact_by_challenge": {group: exact[group] for group in groups},
        **stats,
    }


def report(args):
    torch.set_num_threads(1)
    tasks = read_jsonl(args.val)
    if not tasks or any(t.get("split") != "val" for t in tasks.values()):
        raise ValueError("use the validation split only")
    prompts = [{"id": uid, "prompt": t["prompt"]} for uid, t in tasks.items()]
    digest = fingerprint(args.val)
    report = {
        "n": len(tasks),
        "by_challenge": dict(Counter(t["challenge"] for t in tasks.values())),
        "decode": {"batch": 48, "max_new_tokens": 192, "greedy": True, "threads": 1},
        "runs": [],
    }
    visits, budgets = {}, {}
    for model in args.models:
        for seed in args.seeds:
            for mode in args.modes:
                folder = checkpoint_dir(args.runs, model, mode, seed, args.pilot_controls)
                conf = json.loads((folder / "config.json").read_text())
                if (conf["model"], conf["init"], conf["seed"]) != (model, mode, seed):
                    raise ValueError(f"{folder}: configuration mismatch")
                shared = {k: conf[k] for k in ("batch", "steps", "threads", "width", "lr", "dropout",
                                               "max_tokens", "presteps", "torch", "fingerprints")}
                shared["symbols"] = conf.get("symbols", 0)
                if conf.get("byte_rate", 0) or conf.get("move_header", 0):
                    raise ValueError(f"{folder}: expected no training perturbations")
                if (shared["fingerprints"]["val"] != digest
                        or shared != report.setdefault("config", shared)):
                    raise ValueError(f"{folder}: inconsistent training schedule or data")
                if conf["params"] != budgets.setdefault(model, conf["params"]):
                    raise ValueError(f"{folder}: parameter count mismatch")
                run = dict(model=model, params=conf["params"], seed=seed, mode=mode,
                           init=conf["init_stats"], scores=[])
                for step in args.steps:
                    file = "last.pt" if step == conf["steps"] else f"step-{step}.pt"
                    output = None
                    if args.details:
                        output = args.details / f"{model}-{mode}-{seed}-{step}.jsonl"
                    row = score(folder / file, step, tasks, prompts, output)
                    seen = row["examples"], row["train_tokens"]
                    if seen != visits.setdefault((seed, step), seen):
                        raise ValueError(f"{folder}: unmatched example or token count")
                    print(model, seed, mode, step, row["passed"], "/", len(tasks), flush=True)
                    run["scores"].append(row)
                report["runs"].append(run)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("prior/runs"))
    parser.add_argument("--pilot-controls", "--controls", type=Path,
                        help="Reuse architecture's random pilot seed 17 or strong controls")
    parser.add_argument("--models", nargs="+", default=["memory", "transformer"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 83])
    parser.add_argument("--modes", nargs="+", default=["random", "lexical", "shuffled"])
    parser.add_argument("--steps", type=int, nargs="+", default=[200, 400, 800, 1200])
    parser.add_argument("--val", type=Path, default=Path("benchmark/data/val.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("prior/validation.json"))
    parser.add_argument("--details", type=Path, help="Local per-example .jsonl files (gitignored)")
    opts = parser.parse_args()
    opts.out.write_text(json.dumps(report(opts), indent=2) + "\n", encoding="utf-8")
