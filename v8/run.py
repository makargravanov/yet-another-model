"""Evaluate synthesis with bounded requests for examples."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
for version in ("v2", "v5", "v6", "v7"):
    sys.path.insert(0, str(ROOT / version))
from bench import Fixture, materialize  # noqa: E402
from editor import EditController  # noqa: E402
from programs import FRESH as V6_FRESH, challenge, compile_program  # noqa: E402
from scan_data import FRESH, STRUCTURAL, audit, make_catalog  # noqa: E402

from interaction import (
    ExampleTool, behavior_classes, key, neural_proposals, prior_ranking,
    public_filter, questions_for, select,
)
from pool import library


CHECKPOINT = ROOT / "v7" / "ast.pt"
SEED = 280_000
STRATEGIES = ("passive", "random", "active")
COMMON_GOAL = "Use the configured prefix maximum convention for the left list. Ask for a concrete example when ambiguous."


def load(path):
    pack = torch.load(path, weights_only=True, map_location="cpu")
    model = EditController()
    model.load_state_dict(pack["model"])
    return model.eval()


def ambiguous_pair(seed):
    before = FRESH[0]
    after = next(spec for spec in V6_FRESH if spec.name == "prefix_peak")
    fixtures = []
    rng = random.Random(seed)
    public = [([], [])]
    for _ in range(5):
        public.append(([rng.randrange(-5, 1) for _ in range(rng.randrange(1, 6))],
                       [rng.randrange(-5, 6) for _ in range(rng.randrange(0, 5))]))
    for program in (before, after):
        task = challenge(seed, replace(program, goal=COMMON_GOAL, returns="Return B."))
        fixture = Fixture(task)
        fixture.public = [(a, b, task.expected_value(a, b, False)) for a, b in public]
        margin = ([5, 8, 13], [])
        fixture.hidden.append((*margin, task.expected_value(*margin, False)))
        fixtures.append(fixture)
    assert fixtures[0].events() == fixtures[1].events()
    assert fixtures[0].public == fixtures[1].public and fixtures[0].hidden != fixtures[1].hidden
    return tuple(fixtures)


def passed(fixture, tree):
    if tree is None:
        return False
    result = fixture.test(tree, hidden=True)
    return result.passed == result.total


def prepare(model, fixture, candidates, seed, samples):
    questions = questions_for(fixture, seed)
    proposals = neural_proposals(model, fixture, seed, samples)
    # Neural and grammar-generated programs enter the same expanded pool.
    merged = (*candidates, *(tree for tree in proposals if tree not in candidates))
    compatible = public_filter(merged, fixture.public)
    ranked = prior_ranking(model, fixture, compatible)
    groups = behavior_classes(ranked, questions)
    neural_candidates = public_filter(proposals, fixture.public)
    neural = neural_candidates[0][0] if neural_candidates else None
    return proposals, ranked, questions, groups, neural


def simulated_answer(fixture):
    return lambda left, right: fixture.task.expected_value(list(left), list(right), False)


def extended_cases(fixture, questions, seed, count=160):
    seen = {*questions, *(key(a, b) for a, b, _ in (*fixture.public, *fixture.hidden))}
    rng = random.Random(seed + 481_993)
    cases = []
    while len(cases) < count:
        question = (
            tuple(rng.randrange(-7, 8) for _ in range(rng.randrange(0, 12))),
            tuple(rng.randrange(-7, 8) for _ in range(rng.randrange(0, 12))),
        )
        if question in seen:
            continue
        seen.add(question)
        a, b = map(list, question)
        cases.append((a, b, fixture.task.expected_value(a, b, False)))
    return cases


def passes_extended(tree, cases):
    function = compile_program(tree)
    return all(function(a, b) == expected for a, b, expected in cases)


def episode(model, fixture, candidates, seed, samples, budget):
    proposals, ranked, questions, groups, neural = prepare(model, fixture, candidates, seed, samples)
    outcomes = {}
    chosen = {}
    audit_cases = extended_cases(fixture, questions, seed)
    for strategy in STRATEGIES:
        tool = ExampleTool(simulated_answer(fixture), questions, budget)
        selected = select(groups, questions, tool, strategy, seed)
        chosen[strategy] = selected
        success = passed(fixture, selected)
        outcomes[strategy] = {"success": success, "extended_success": success and passes_extended(selected, audit_cases),
                              "queries": len(tool.log), "no_candidate": selected is None}
    details = {
        "neural": passed(fixture, neural), "neural_oracle": any(passed(fixture, tree) for tree in proposals),
        "expanded_oracle": any(passed(fixture, tree) for _, tree, _ in ranked),
        "classes_oracle": any(passed(fixture, tree) for tree in groups.values()),
        "public_survivors": len(ranked), "behavior_classes": len(groups),
    }
    return details, outcomes, chosen


def totals():
    return {
        "episodes": 0, "neural": 0, "neural_oracle": 0, "expanded_oracle": 0,
        "classes_oracle": 0, "public_survivors": 0, "behavior_classes": 0,
        **{strategy: {"success": 0, "extended_success": 0, "queries": 0, "no_candidate": 0} for strategy in STRATEGIES},
    }


def collect(row, detail, strategies):
    row["episodes"] += 1
    for name, value in detail.items():
        row[name] += value
    for strategy, result in strategies.items():
        for name, value in result.items():
            row[strategy][name] += value


def evaluate(args):
    started = time.perf_counter()
    catalog, scans = make_catalog()
    seeds, candidates = library(catalog)
    existing = frozenset(seeds)
    model = load(args.checkpoint)
    report = {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_unchanged": True, "model_samples_per_episode": args.samples,
        "example_budget": args.budget, "extended_hidden_cases_per_episode": 160,
        "seed_programs": len(seeds), "expanded_programs": len(candidates),
        "split_audit": audit(catalog, scans), "runs": {},
    }
    print(f"seed_programs={len(seeds)} expanded_programs={len(candidates)}", flush=True)
    for label, specs in (("v7_scans", FRESH), ("v7_structural", STRUCTURAL)):
        rows = defaultdict(totals)
        for index, spec in enumerate(specs):
            rows[spec.name]["exact_tree_in_training"] = spec.tree in existing
            rows[spec.name]["exact_tree_in_library"] = spec.tree in candidates
            for sample in range(args.examples):
                seed = SEED + 1000 * index + sample
                fixture = Fixture(challenge(seed, spec))
                detail, strategies, _ = episode(model, fixture, candidates, seed, args.samples, args.budget)
                collect(rows[spec.name], detail, strategies)
            print(json.dumps({spec.name: rows[spec.name]}), flush=True)
        report["runs"][label] = dict(rows)

    ambiguous = totals()
    pair_success = dict.fromkeys(STRATEGIES, 0)
    for index in range(args.pairs):
        seed = SEED + 15_000 + index
        fixtures = ambiguous_pair(seed)
        results = []
        selected = []
        for fixture in fixtures:
            detail, strategies, choice = episode(model, fixture, candidates, seed, args.samples, args.budget)
            collect(ambiguous, detail, strategies)
            results.append(strategies)
            selected.append(choice)
        assert selected[0]["passive"] == selected[1]["passive"]
        for strategy in STRATEGIES:
            pair_success[strategy] += all(result[strategy]["success"] for result in results)
    ambiguous["pairs"] = args.pairs
    ambiguous["both_variants_solved"] = pair_success
    report["runs"]["ambiguous"] = ambiguous
    report["seconds"] = round(time.perf_counter() - started, 3)
    print(json.dumps({"ambiguous": ambiguous, "seconds": report["seconds"]}), flush=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def interactive_answer(left, right):
    message = f"Expected output for left={list(left)}, right={list(right)}: "
    while True:
        try:
            return int(input(message))
        except ValueError:
            print("Enter an integer.")


def demo(args):
    catalog, _ = make_catalog()
    _, candidates = library(catalog)
    if args.program == "ambiguous":
        fixture = ambiguous_pair(args.seed)[args.variant]
    else:
        specs = {spec.name: spec for spec in (*FRESH, *STRUCTURAL)}
        fixture = Fixture(challenge(args.seed, specs[args.program]))
    model = load(args.checkpoint)
    _, ranked, questions, groups, _ = prepare(model, fixture, candidates, args.seed, args.samples)
    print(f"[task] {fixture.task.instruction}", flush=True)
    print(f"[public] {len(fixture.public)} tests. {len(ranked)} compatible trees. {len(groups)} distinct behaviors.", flush=True)
    answer = interactive_answer if args.interactive else simulated_answer(fixture)
    tool = ExampleTool(answer, questions, args.budget)
    selected = select(groups, questions, tool, args.strategy, args.seed)
    for row in tool.log:
        print(f"[example] {json.dumps(row)}")
    if selected is None:
        print("No candidate matches all observations.")
        return 1
    with tempfile.TemporaryDirectory(prefix="recurrent-v8-") as directory:
        text, report, preserved = materialize(fixture, selected, directory)
    print(text)
    print(f"[hidden] {report} Other functions preserved: {preserved}.")
    extended = passes_extended(selected, extended_cases(fixture, questions, args.seed))
    print(f"[extended hidden] All 160 cases passed: {extended}.")
    return 0 if preserved and passed(fixture, selected) and extended else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("evaluate", evaluate), ("demo", demo)):
        group = subcommands.add_parser(name)
        group.add_argument("--checkpoint", default=str(CHECKPOINT))
        group.add_argument("--samples", type=int, default=16)
        group.add_argument("--budget", type=int, default=3)
        group.set_defaults(run=run)
        if name == "evaluate":
            group.add_argument("--examples", type=int, default=8, help="Episodes per held-out algorithm")
            group.add_argument("--pairs", type=int, default=16)
            group.add_argument("--output", default="results.json")
        else:
            group.add_argument("--program", choices=("ambiguous", *(spec.name for spec in (*FRESH, *STRUCTURAL))),
                               default="ambiguous")
            group.add_argument("--strategy", choices=STRATEGIES, default="active")
            group.add_argument("--seed", type=int, default=SEED + 15_000)
            group.add_argument("--variant", type=int, choices=(0, 1), default=0)
            group.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
