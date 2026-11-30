"""Controlled comparison of direct AST decoding and explicit read dependencies."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import tempfile

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
for version in ("v2", "v5", "v6"):
    sys.path.insert(0, str(ROOT / version))
from bench import Fixture, initial_state, materialize  # noqa: E402
from editor import EditController, choose  # noqa: E402
from grammar import MAX_BODY, MAX_RESULT, Node, parse  # noqa: E402
from policy import encode_event  # noqa: E402
from programs import challenge  # noqa: E402

from plan import MAX_PLAN, SOFT_LIMIT, Cursor, encode, render
from scan_data import FRESH, STRUCTURAL, audit, make_catalog, matched_pairs


BASE = ROOT / "v6" / "controller.pt"
TEST_SEED = 240_000
MODES = ("ast", "plan")


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = EditController()
    model.load_state_dict(checkpoint.pop("model"))
    return model.eval(), checkpoint


def pad(tokens, length):
    if len(tokens) > length:
        raise ValueError(f"{len(tokens)} productions exceed budget {length}")
    return (*tokens, *((Node.PAD,) * (length - len(tokens))))


def make_dataset(catalog, scans, count, seed):
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        spec = catalog[index] if index < len(catalog) else rng.choice(scans if index % 2 == 0 else catalog)
        fixture = Fixture(challenge(index, spec, "train"))
        events = fixture.events()
        plan_tokens = encode(spec.body)
        rows.append((
            [int(event) for event, _ in events], [encode_event(event, message) for event, message in events],
            pad(spec.body, MAX_BODY), pad(plan_tokens, MAX_PLAN), pad(spec.result, MAX_RESULT),
        ))
    return tuple(torch.tensor(field) for field in zip(*rows, strict=True))


def state_for_batch(model, events, tokens):
    state = model.initial_state(tokens.shape[0])
    for index in range(tokens.shape[1]):
        state = model.observe(state, events[:, index], tokens[:, index])
    return state


def sequence_loss(model, context, labels):
    length = int(labels.ne(Node.PAD).sum(dim=-1).max())
    labels = labels[:, :length]
    scores = model.teacher(context, labels)
    return F.cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=Node.PAD)


def sample_plan(model, context, temperature, generator):
    hidden = F.pad(context, (0, 16)).unsqueeze(0)
    previous = torch.tensor([[Node.START]], device=context.device)
    cursor = Cursor()
    tokens = []
    while cursor.pending is not None:
        _, allowed = cursor.pending
        if cursor.length >= SOFT_LIMIT:
            token = allowed[0]
        else:
            features, hidden = model.program_decoder(
                torch.cat((model.production_embedding(previous), context[:, None]), dim=-1), hidden,
            )
            scores = model.productions(features)[0, 0, list(allowed)]
            token = allowed[choose(scores, temperature, generator)]
        cursor.append(token)
        tokens.append(token)
        previous = previous.new_full((1, 1), token)
    parse(cursor.body, "block", MAX_BODY)
    return cursor.body, tuple(tokens)


def candidate(model, state, mode, temperature, generator):
    if mode == "ast":
        return model.program(state, temperature, generator), None
    body_context, result_context = model.contexts(state)
    body, tokens = sample_plan(model, body_context, temperature, generator)
    result = model.sample(result_context, "number", MAX_RESULT, temperature, generator)
    return (body, result), tokens


def passed(fixture, tree):
    check = fixture.test(tree, hidden=True)
    return check.passed == check.total


@torch.inference_mode()
def validation(model, mode, scans, count=24):
    correct = 0
    for index in range(count):
        fixture = Fixture(challenge(110_000 + index, scans[index * 7 % len(scans)], "validation"))
        try:
            tree, _ = candidate(model, initial_state(model, fixture), mode, 0, torch.Generator())
        except ValueError:
            continue
        correct += passed(fixture, tree)
    return correct


def checkpoint_path(directory, mode):
    return Path(directory) / f"{mode}.pt"


def train(args):
    catalog, scans = make_catalog()
    print(json.dumps(audit(catalog, scans)), flush=True)
    dataset = make_dataset(catalog, scans, args.examples, args.seed)
    for mode in args.mode:
        torch.manual_seed(args.seed)
        model, _ = load(args.base)
        print(f"mode={mode} parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.01)
        for epoch in range(args.epochs):
            model.train()
            losses = []
            for indices in torch.randperm(args.examples).split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                events, tokens, ast_labels, plan_labels, result = (field[indices] for field in dataset)
                body_context, result_context = model.contexts(state_for_batch(model, events, tokens))
                body = ast_labels if mode == "ast" else plan_labels
                loss = sequence_loss(model, body_context, body) + sequence_loss(model, result_context, result)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                losses.append(loss.item())
            model.eval()
            score = validation(model, mode, scans)
            print(f"mode={mode} epoch={epoch+1} loss={sum(losses)/len(losses):.5f} validation={score}/24", flush=True)
        torch.save({
            "model": model.state_dict(), "mode": mode, "seed": args.seed, "epochs": args.epochs,
            "examples": args.examples, "batch_size": args.batch_size, "validation": score,
        }, checkpoint_path(args.directory, mode))


@torch.inference_mode()
def run_episode(model, mode, fixture, seed, samples, budget):
    state = initial_state(model, fixture)
    generator = torch.Generator().manual_seed(seed)
    trees = {}
    first = selected = None
    public_score = -1
    public_runs = invalid = 0
    for index in range(samples):
        temperature = 0 if index == 0 else (0.65 if index % 2 else 1.05)
        try:
            tree, plan = candidate(model, state, mode, temperature, generator)
        except ValueError:
            invalid += 1
            continue
        if index == 0:
            first = tree
        if tree in trees:
            continue
        trees[tree] = plan
        if public_runs < budget:
            check = fixture.test(tree)
            public_runs += 1
            if check.passed > public_score:
                selected, public_score = tree, check.passed
    # Hidden results enter only the offline report after public selection is complete.
    hidden = {tree: passed(fixture, tree) for tree in trees}
    return {
        "first": hidden.get(first, False), "oracle": any(hidden.values()), "selected": hidden.get(selected, False),
        "invalid_decodings": invalid, "distinct_candidates": len(trees), "public_runs": public_runs,
    }


@torch.inference_mode()
def contrast_control(model, mode, pairs, count):
    correct = both = same = tested = 0
    for index in range(count * 16):
        programs = pairs[index % len(pairs)]
        fixtures = [Fixture(challenge(260_000 + index, program)) for program in programs]
        if fixtures[0].events()[1:] != fixtures[1].events()[1:]:
            continue
        if fixtures[0].hidden == fixtures[1].hidden:
            continue
        predictions = []
        scores = []
        for fixture in fixtures:
            try:
                tree, _ = candidate(model, initial_state(model, fixture), mode, 0, torch.Generator())
            except ValueError:
                tree = None
            predictions.append(tree)
            scores.append(tree is not None and passed(fixture, tree))
        correct += sum(scores)
        both += all(scores)
        same += predictions[0] == predictions[1]
        tested += 1
        if tested == count:
            break
    return {"pairs": tested, "correct_programs": correct, "both_correct": both, "same_prediction": same,
            "identical_source_and_initial_test": True}


def evaluate(args):
    catalog, scans = make_catalog()
    pairs = matched_pairs(scans)
    report = {"split_audit": audit(catalog, scans), "samples": args.samples,
              "public_budget": args.budget, "distinct_contrast_pairs": len(pairs), "runs": {}}
    for arm in ("v6", *MODES):
        mode = "ast" if arm == "v6" else arm
        model, metadata = load(args.base if arm == "v6" else checkpoint_path(args.directory, arm))
        groups = {}
        for label, specs, count, seed in (
            ("fresh", FRESH, args.examples, TEST_SEED),
            ("new_structure", STRUCTURAL, max(2, args.examples // 2), TEST_SEED + 10_000),
        ):
            rows = defaultdict(lambda: {"episodes": 0, "first": 0, "oracle": 0, "selected": 0,
                                        "invalid_decodings": 0, "distinct_candidates": 0, "public_runs": 0})
            for index in range(count):
                spec = specs[index % len(specs)]
                stats = run_episode(model, mode, Fixture(challenge(seed + index, spec)),
                                    seed + index, args.samples, args.budget)
                group = rows[spec.name]
                group["episodes"] += 1
                for key, value in stats.items():
                    group[key] += value
            groups[label] = dict(rows)
        control = contrast_control(model, mode, pairs, args.examples)
        row = {"parameters": sum(p.numel() for p in model.parameters()), "training": metadata,
               **groups, "order_control": control}
        report["runs"][arm] = row
        print(json.dumps({arm: {**groups, "order_control": control}}), flush=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def demo(args):
    catalog, scans = make_catalog()
    choices = {program.name: program for program in (*catalog, *FRESH, *STRUCTURAL)}
    spec = choices[args.program]
    fixture = Fixture(challenge(args.task_seed, spec))
    model, _ = load(checkpoint_path(args.directory, args.mode))
    state = initial_state(model, fixture)
    tree, tokens = candidate(model, state, args.mode, 0, torch.Generator())
    print(f"[task] {fixture.task.instruction}")
    print(f"[initial public] {fixture.initial_check().message}")
    if tokens is not None:
        print(f"[plan] {render(tokens)}")
    print(f"[public] {fixture.test(tree).message}")
    with tempfile.TemporaryDirectory(prefix="recurrent-v7-") as directory:
        text, report, preserved = materialize(fixture, tree, directory)
    print(text)
    print(f"[hidden] {report} Other functions preserved: {preserved}.")
    return 0 if passed(fixture, tree) and preserved else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("train", train), ("evaluate", evaluate), ("demo", demo)):
        group = subcommands.add_parser(name)
        group.add_argument("--directory", default=".")
        group.set_defaults(run=run)
        if name in ("train", "evaluate"):
            group.add_argument("--base", default=str(BASE))
        if name == "train":
            group.add_argument("--examples", type=int, default=4096)
            group.add_argument("--epochs", type=int, default=8)
            group.add_argument("--batch-size", type=int, default=96)
            group.add_argument("--seed", type=int, default=42)
            group.add_argument("--mode", nargs="+", choices=MODES, default=MODES)
        elif name == "evaluate":
            group.add_argument("--examples", type=int, default=64)
            group.add_argument("--samples", type=int, default=16)
            group.add_argument("--budget", type=int, default=8)
            group.add_argument("--output", default="results.json")
        else:
            group.add_argument("--mode", choices=MODES, default="plan")
            group.add_argument("--program", default="peak_before")
            group.add_argument("--task-seed", type=int, default=TEST_SEED)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
