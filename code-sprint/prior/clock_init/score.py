"""Greedy scores on the combined validation split only; no sealed inputs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import process_time

import torch

from architecture.common import fingerprint
from architecture.generate import generate, load
from benchmark.evaluate import individual, read_jsonl
from .experiment import MODES, RUNS, TRAIN, VAL

CONTROL = Path("combined/runs/symbols-clock-w128-17")


def summarize(results):
    return dict(n=len(results), passed=sum(r["passed"] for r in results),
                exact=sum(r["exact"] for r in results), valid=sum(r["syntax_valid"] for r in results),
                case_only=sum(r["passed"] and not r["exact"] for r in results))


def score(folder, name, step, tasks, prompts, view):
    ckpt = folder / ("last.pt" if step == 1800 else f"step-{step}.pt")
    model, vocab, meta = load(ckpt)
    digest = hashlib.sha256(json.dumps(vocab.tokens).encode()).hexdigest()
    if meta["step"] != step or digest != view.setdefault("vocabulary", digest):
        raise ValueError(f"{name}: checkpoint position or vocabulary mismatch")
    start = process_time()
    predictions, stats = generate(model, vocab, prompts, batch_size=48, max_new_tokens=192)
    decode_cpu = process_time() - start
    by_id = {p["id"]: p for p in predictions}
    start = process_time()
    results = list(individual(tasks, by_id))
    check_cpu = process_time() - start
    suites = defaultdict(list)
    for result in results:
        suites[tasks[result["id"]]["suite"]].append(result)
    subsets = {
        "no_repair": summarize([r for r in results if tasks[r["id"]]["suite"] != "repair"]),
        "novel_wording": summarize([r for r in results if "wording" in tasks[r["id"]]["challenge"]]),
    }
    detail_path = RUNS / "details" / f"{name}-{step}.jsonl"
    detail_path.parent.mkdir(exist_ok=True, parents=True)
    with detail_path.open("w", encoding="utf-8") as file:
        for r in results:
            print(json.dumps(dict(r, code=by_id[r["id"]]["code"])), file=file)
    point = dict(step=step, examples=meta["examples"], train_tokens=meta["target_tokens"],
                 train_cpu_s=meta["train_cpu_sec"], val_nll=round(meta["val_nll"], 6),
                 gen_cpu_s=round(decode_cpu, 5), check_cpu_s=round(check_cpu, 5),
                 suites={k: summarize(v) for k, v in suites.items()}, subsets=subsets,
                 checkpoint_sha256=fingerprint(ckpt), details_sha256=fingerprint(detail_path),
                 **stats, **summarize(results))
    print(name, step, point["passed"], "passes,", point["exact"], "exact,", point["valid"],
          "valid,", {k: v["passed"] for k, v in point["suites"].items()}, flush=True)
    return point, {r["id"] for r in results if r["passed"]}


def paired(passed, seed, step, subgroup, keys):
    def contrast(treatment, control):
        a, b = passed[treatment, step] & keys, passed[control, step] & keys
        return {"wins": len(a - b), "losses": len(b - a), "both": len(a & b)}

    return dict(seed=seed, step=step, subgroup=subgroup, unit_over_random=contrast("unit", "random"),
                balanced_over_unit=contrast("balanced", "unit"),
                balanced_over_random=contrast("balanced", "random"))


def report(args):
    torch.set_num_threads(1)
    tasks = read_jsonl(VAL)
    if not tasks or any(t.get("split") != "val" for t in tasks.values()):
        raise ValueError("the clock study is validation-only")
    prompts = [{"id": uid, "prompt": t["prompt"]} for uid, t in tasks.items()]
    hashes = {"train": fingerprint(TRAIN), "val": fingerprint(VAL)}
    output = {"runs": {}, "paired": [], "generation": {"greedy": True, "threads": 1, "batch": 48, "max_new": 192}}
    groups = {"all": set(tasks), "no_repair": {k for k, v in tasks.items() if v["suite"] != "repair"}}
    visits = {}
    for seed in args.seeds:
        passed = {}
        for mode in MODES:
            name = f"{mode}-{seed}"
            folder = RUNS / name
            if mode == "random" and seed == 17 and not folder.exists():
                folder = CONTROL
            conf = json.loads((folder / "config.json").read_text())
            init = conf.get("clock_start", {"mode": "random"})
            if (conf["seed"] != seed or init["mode"] != mode
                    or any(conf.get(k, 0) for k in ("byte_rate", "move_header", "address_loss", "presteps",
                                                   "arg_slots", "arg_control", "pretrain", "vocab_train"))):
                raise ValueError(f"{name}: unexpected training condition")
            same = {k: conf[k] for k in ("model", "init", "width", "symbols", "batch", "steps", "threads",
                                         "lr", "dropout", "torch", "params", "train_n", "val_n", "fingerprints")}
            if same["fingerprints"] != hashes or same != output.setdefault("shared", same):
                raise ValueError(f"{name}: unmatched data or training schedule")
            points = []
            for step in args.steps:
                point, passed[mode, step] = score(folder, name, step, tasks, prompts, output)
                seen = point["examples"], point["train_tokens"]
                if visits.setdefault((seed, step), seen) != seen:
                    raise ValueError(f"{name}: unmatched training budget")
                points.append(point)
            output["runs"][name] = dict(start=init, scores=points)
        for step in args.steps:
            for group, keys in groups.items():
                output["paired"].append(paired(passed, seed, step, group, keys))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 83])
    parser.add_argument("--steps", type=int, nargs="+", default=[600, 1200, 1800])
    parser.add_argument("--out", type=Path, default=Path("prior/clock_init/validation.json"))
    cli = parser.parse_args()
    cli.out.write_text(json.dumps(report(cli), indent=2) + "\n", encoding="utf-8")
