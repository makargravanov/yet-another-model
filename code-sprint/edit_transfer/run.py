"""Freeze models and validate practical probes; then score a fixed edit transfer suite."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import time

import torch

from architecture.common import fingerprint
from architecture.generate import load
from benchmark.evaluate import evaluate, read_jsonl
from broad_edit.prepare import KINDS, rules
from broad_edit_action.actions import apply, build_action
from broad_edit_action.constrained import greedy_action, rank
from broad_mix.prepare import group_key
from edit_transfer.tasks import FIXTURES


HERE = Path("edit_transfer")
MODEL_ROOT = Path("broad_edit_action/runs")
PIN = HERE / "frozen.json"


def model_paths():
    return {
        f"{arch}-{seed}-{data}": MODEL_ROOT / (f"{arch}-{seed}" if data == "literal" else
                                                   f"{arch}-semantic-mix-{seed}") / "last.pt"
        for arch in ("stencil", "rotary") for seed in (17, 83)
        for data in ("literal", "mixed")
    }


def fixtures():
    kinds = {(r.old, r.new): KINDS[r.family] for r in rules()}
    rows = []
    for family, source, changes in FIXTURES:
        programs = [apply(source + "\n# probe", build_action(old, new))
                    for _, old, new, _ in changes]
        for i, (request, old, new, probes) in enumerate(changes):
            tests = [dict(args=args, expected=expected) for args, expected in probes]
            if (not evaluate(programs[i], tests)["passed"]
                or evaluate(source, tests)["passed"]
                or evaluate(programs[1-i], tests)["passed"]):
                raise ValueError(f"{family}: non-distinguishing fixture")
            explicit = f"Replace the {kinds[old,new]} {old} with {new}."
            def prompt(s):
                return source+"\n# "+s+" Return the full function."
            rows.append((family, dict(natural=prompt(request), explicit=prompt(explicit)),
                         source, programs[i], tests))
    return rows


def freeze_or_verify(rows, mode):
    train = Path("broad_edit/cache/train.jsonl")
    shape = {group_key(r[k]) for r in read_jsonl(train).values() for k in ("original","code")}
    matches = sorted({family for family, _, source, expected, _ in rows
                      if group_key(source) in shape or group_key(expected) in shape})
    if matches:
        raise ValueError(f"Exact normalized train-structure overlaps: {matches}")
    info = {"fixtures_sha256": fingerprint(HERE / "tasks.py"),
            "scorer_sha256": fingerprint(HERE / "run.py"),
            "candidate_inference_sha256": fingerprint(Path("broad_edit_action/constrained.py")),
            "one_edit_train_sha256": fingerprint(train),
            "cases": len(rows), "families": len(FIXTURES), "normalized_overlaps": matches,
            "checkpoints": {name: fingerprint(p) for name, p in model_paths().items()}}
    for p in model_paths().values():
        meta = torch.load(p, map_location="cpu", weights_only=True)["meta"]
        if meta["step"] != 1800:
            raise ValueError(f"Require completed checkpoint: {p.parent.name}")
    if mode == "freeze":
        if PIN.exists():
            raise ValueError("This audit is already frozen")
        PIN.write_text(json.dumps(info, indent=2)+"\n")
    elif info != json.loads(PIN.read_text()):
        raise ValueError("Mismatch with frozen scope, fixtures or checkpoints")
    return info


def measured(rows, model, vocab, style, decoding):
    passed = Counter()
    costs = []
    notes = []
    for family, prompts, _, _, tests in rows:
        prompt = prompts[style]  # Candidate methods do not receive cases.
        now = time.process_time()
        if decoding == "greedy":
            predicted = greedy_action(model, vocab, prompt)
        else:
            predicted, _ = rank(model, vocab, prompt)
        costs.append(time.process_time() - now)
        code = apply(prompt, predicted)
        status = evaluate(code, tests)["status"]
        notes.append(status)
        passed[family] += status == "pass"
    return dict(passed=sum(passed.values()),
                both=sum(n == 2 for n in passed.values()),
                statuses=Counter(notes), cpu_sec=round(sum(costs),4))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "score"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = fixtures()
    result = freeze_or_verify(rows, args.mode)
    if args.mode == "freeze":
        return
    result["results"] = {}
    for name,p in model_paths().items():
        model,vocab,_ = load(p)
        result["results"][name] = {
            style: {method: measured(rows, model, vocab, style, method)
                    for method in ("greedy", "constrained")}
            for style in ("explicit", "natural")}
    (HERE / "validation.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
