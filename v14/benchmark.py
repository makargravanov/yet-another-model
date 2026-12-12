"""Paired tests against the published v13 models. All splits precede formatting."""

import argparse
import json
from contextlib import chdir

import torch

from memory import OLD, ROOT, load

# isort: split
from corpus import books
from evaluate import PROMPTS, sample, score
from mixed import NAMES
from spacing import render
from stress import replace, variants
from tasks import measure, test_groups

GAPS = (0, 1, 2, 4, 8, 16)
STAGES = ("mixed", "fixed", "varied", "balanced")


def tests():
    base = test_groups()
    code = base["code_2"]
    groups = variants()
    for gap in GAPS:
        sep = " " * gap + "=" + " " * gap
        groups[f"spaces_{gap}"] = [render(g, [sep, sep]) for g in code]
    del groups["code_compact"]
    groups["asymmetric"] = [render(g, ["= ", " ="]) for g in code]
    groups["uneven"] = [render(g, ["     =", "=         "]) for g in code]
    groups["tabs"] = [render(g, ["\t=\t", "\t=\t"]) for g in code]
    groups["common_prefix"] = [replace(g, NAMES, ["item_" + n for n in NAMES]) for g in code]
    groups["common_suffix"] = [replace(g, NAMES, [n + "_item" for n in NAMES]) for g in code]
    groups["overwrite"] = []
    for group in code:
        source = group[0][0]
        a = source[0]
        digit = str((int(group[0][2]) + 1) % 10)
        if digit == group[1][2].strip():
            digit = str((int(digit) + 1) % 10)
        source += f"{a} = {digit}\n"
        groups["overwrite"].append(
            [(source, group[0][1], digit + "\n"), (source, group[1][1], group[1][2])]
        )
    groups.update({k: v for k, v in base.items() if k != "code_2"})
    return groups


def checkpoint(version, stage, seed):
    if stage == "balanced":
        return ROOT / f"{version}-balanced-{seed}.pt"
    if version == "v14":
        return ROOT / f"{stage}-{seed}.pt"
    if stage == "mixed":
        return OLD / f"mixed-graph-{seed}.pt"
    return OLD / "spacing" / f"{stage}-{seed}.pt"


def show(label, stats):
    print(label, {k: v["correct"] for k, v in stats.items()}, flush=True)


def evaluate(seed, version, stage, sets):
    path = checkpoint(version, stage, seed)
    model, alpha = load(path)
    label = f"{version}-{stage}-{seed}"
    res = {"weights": str(path.relative_to(ROOT.parent)), "full": {}}
    for task, groups in sets.items():
        res["full"][task] = measure(model, alpha, groups)
    show(label, res["full"])
    if version == "v14":
        cut = ("spaces_1", "spaces_4", "story_2", "code_3", "write_known")
        res["no_read"] = {name: measure(model, alpha, sets[name], cut=True) for name in cut}
    if stage == "balanced" or (stage == "mixed" and version == "v14"):
        with chdir(OLD):
            texts = books("test")
        res["books"] = score(model, alpha, texts)
        res["samples"] = [{"prompt": p, "continuation": sample(model, alpha, p)} for p in PROMPTS]
    elif version == "v13":
        if stage == "mixed":
            res["books"] = json.loads(path.with_suffix(".eval.json").read_text())["test"]
            baseline = json.loads(path.with_suffix(".tasks.json").read_text())["full"]
            for name in baseline:
                actual = res["full"]["spaces_1" if name == "code_2" else name]
                assert actual["correct"] == baseline[name]["correct"]
        else:
            baseline = json.loads(path.with_suffix(".json").read_text())["test"]
            for name, task in (
                ("compact", "spaces_0"),
                ("standard", "spaces_1"),
                ("double", "spaces_2"),
                ("one_sided", "asymmetric"),
            ):
                assert res["full"][task]["correct"] == baseline[name]["correct"]
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    (dest / f"{label}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=("v13", "v14"))
    p.add_argument("--seed", type=int)
    p.add_argument("--stage", choices=STAGES)
    args = p.parse_args()
    torch.set_num_threads(1)
    groups = tests()
    for version in [args.version] if args.version else ["v13", "v14"]:
        for seed in [args.seed] if args.seed else [17, 83]:
            for stage in [args.stage] if args.stage else STAGES:
                evaluate(seed, version, stage, groups)
