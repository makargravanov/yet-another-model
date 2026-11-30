"""Measure search and train local repair using programs produced by v5."""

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
sys.path.insert(0, str(ROOT / "v2"))
sys.path.insert(0, str(ROOT / "v5"))
from grammar import MAX_BODY, MAX_RESULT, RULES, Node, Prefix  # noqa: E402
from policy import encode_event  # noqa: E402

from bench import Fixture, initial_state, materialize, oracle_at_k, repair_events, search
from editor import EditController, changes, replace_subtree, sites
from programs import DEV, FRESH, TRAINING, audit, challenge


SEED = 200_000
CHECKPOINT = ROOT / "v5" / "controller.pt"


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = EditController()
    model.load_state_dict(checkpoint.pop("model"))
    return model.eval(), checkpoint


def padd(tokens, length):
    return (*tokens, *((Node.PAD,) * (length - len(tokens))))


def events_tensor(events):
    return [int(event) for event, _ in events], [encode_event(event, message) for event, message in events]


def pack(rows):
    return tuple(torch.tensor(field) for field in zip(*rows, strict=True))


def dataset(count, seed):
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        spec = TRAINING[index] if index < len(TRAINING) else rng.choice(TRAINING)
        fixture = Fixture(challenge(index, spec, "train"))
        rows.append((*events_tensor(fixture.events()), padd(spec.body, MAX_BODY), padd(spec.result, MAX_RESULT)))
    return pack(rows)


@torch.inference_mode()
def mine(model, attempts, seed):
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    rows = []
    stats = {"sampled": 0, "failed_public": 0, "trainable_edits": 0, "improved_public": 0, "one_edit_fixes": 0}
    for index in range(attempts):
        spec = rng.choice(TRAINING)
        fixture = Fixture(challenge(20_000 + index, spec, "train"))
        state = initial_state(model, fixture)
        current = model.program(state, 0.65 if index % 2 else 1.05, generator)
        check = fixture.test(current)
        stats["sampled"] += 1
        if check.passed == check.total:
            continue
        stats["failed_public"] += 1
        alternatives = []
        for site, replacement in changes(current[0], spec.body):
            try:
                new_body = replace_subtree(current[0], site, replacement)
            except ValueError:
                continue
            score = fixture.test((new_body, current[1])).passed
            alternatives.append((score, -len(replacement), site, replacement))
        if not alternatives:
            continue
        score, _, site, replacement = max(alternatives, key=lambda value: value[:2])
        stats["trainable_edits"] += 1
        stats["improved_public"] += score > check.passed
        stats["one_edit_fixes"] += score == check.total
        events = (*fixture.events(), *repair_events(current, check))
        rows.append((*events_tensor(events), padd(spec.body, MAX_BODY), padd(spec.result, MAX_RESULT),
                     padd(current[0], MAX_BODY), site.start, padd(replacement, MAX_BODY)))
    if not rows:
        raise ValueError("No body repair samples could be mined")
    return pack(rows), stats


def encode(model, events, tokens):
    state = model.initial_state(tokens.shape[0])
    for index in range(tokens.shape[1]):
        state = model.observe(state, events[:, index], tokens[:, index])
    return state


def sequence_loss(model, context, labels):
    length = int(labels.ne(Node.PAD).sum(dim=-1).max())
    labels = labels[:, :length]
    logits = model.teacher(context, labels)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=Node.PAD)


def full_loss(model, state, body, result):
    return sum(sequence_loss(model, context, labels)
               for context, labels in zip(model.contexts(state), (body, result), strict=True))


def repair_loss(model, batch):
    events, tokens, body, result, current, pointer, replacement = batch
    state = encode(model, events, tokens)
    context, _ = model.contexts(state)
    logits, features = model.pointers(context, current)
    selected = features[torch.arange(features.shape[0]), pointer]
    localized = model.replacement_context(context, selected)
    return (0.5 * full_loss(model, state, body, result)
            + 0.4 * F.cross_entropy(logits, pointer) + sequence_loss(model, localized, replacement))


@torch.inference_mode()
def validation(model, count=24):
    result = 0
    for index in range(count):
        spec = TRAINING[(index * 19) % len(TRAINING)]
        fixture = Fixture(challenge(100_000 + index, spec, "validation"))
        candidate = model.program(initial_state(model, fixture), 0, torch.Generator())
        check = fixture.test(candidate, hidden=True)
        result += check.passed == check.total
    return result


def train(args):
    print(json.dumps(audit()), flush=True)
    torch.manual_seed(args.seed)
    model, _ = load(args.base)
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    data = dataset(args.examples, args.seed)
    repairs, stats = mine(model, args.mine, args.seed + 11)
    print(f"mining={json.dumps(stats)}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.01)
    best = (-1, float("-inf"))
    for epoch in range(args.epochs):
        model.train()
        losses = []
        repair_losses = []
        for index, batch in enumerate(torch.randperm(args.examples).split(args.batch_size)):
            optimizer.zero_grad(set_to_none=True)
            events, tokens, body, result = (field[batch] for field in data)
            loss = full_loss(model, encode(model, events, tokens), body, result)
            if epoch >= 2 and index % 2 == 0:
                selected = torch.randint(repairs[0].shape[0], (min(32, args.batch_size),))
                edit = repair_loss(model, tuple(field[selected] for field in repairs))
                loss = loss + 0.65 * edit
                repair_losses.append(edit.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
        mean = sum(losses) / len(losses)
        model.eval()
        score = validation(model)
        rank = (score, -mean)
        if epoch >= 2 and rank > best:
            best = rank
            torch.save({
                "model": model.state_dict(), "seed": args.seed, "epochs_trained": epoch + 1,
                "training_examples": args.examples, "training_programs": len({p.tree for p in TRAINING}),
                "mining": stats, "validation": {"success": score, "episodes": 24},
            }, args.checkpoint)
        local = sum(repair_losses) / max(1, len(repair_losses))
        print(f"epoch={epoch+1} loss={mean:.5f} repair_loss={local:.5f} validation={score}/24", flush=True)


def assess_oracle(model, specs, count, limit):
    rows = defaultdict(lambda: {"episodes": 0, "pass_at_1": 0, "pass_at_k": 0, "distinct_candidates": 0})
    for index in range(count):
        spec = specs[index % len(specs)]
        fixture = Fixture(challenge(SEED + index, spec))
        first, found, distinct = oracle_at_k(model, fixture, limit, SEED + index)
        group = rows[spec.name]
        group["episodes"] += 1
        group["pass_at_1"] += first
        group["pass_at_k"] += found
        group["distinct_candidates"] += distinct
    return dict(rows)


def assess_search(model, specs, count, budget):
    rows = {kind: defaultdict(lambda: {"episodes": 0, "success": 0, "public_runs": 0})
            for kind in ("full", "local")}
    for index in range(count):
        spec = specs[index % len(specs)]
        fixture = Fixture(challenge(SEED + index, spec))
        initial = []
        for kind in rows:
            _, history, success = search(model, fixture, kind, budget, SEED + index)
            initial.append(history[0][0])
            group = rows[kind][spec.name]
            group["episodes"] += 1
            group["success"] += success
            group["public_runs"] += len(history)
        assert initial[0] == initial[1]
    return {kind: dict(groups) for kind, groups in rows.items()}


@torch.inference_mode()
def repair_control(model, count, budget):
    base, _ = load(CHECKPOINT)
    generator = torch.Generator().manual_seed(SEED + 307)
    rows = {kind: {"success": 0, "public_runs": 0} for kind in ("full", "local")}
    attempted = tested = 0
    witness = None
    for index in range(count * 3):
        program = TRAINING[(index * 19) % len(TRAINING)]
        fixture = Fixture(challenge(300_000 + index, program))
        starting = base.program(initial_state(base, fixture), 0.85, generator)
        attempted += 1
        check = fixture.test(starting)
        if check.passed == check.total:
            continue
        tested += 1
        for kind in rows:
            selected, history, success = search(model, fixture, kind, budget, SEED + index, starting=starting)
            rows[kind]["success"] += success
            rows[kind]["public_runs"] += len(history)
            if kind == "local" and success and witness is None:
                witness = {"task_seed": 300_000 + index, "program": program.name,
                           "search_seed": SEED + index, "starting": starting,
                           "selected": selected, "public_checks": [row[1:] for row in history]}
        if tested == count:
            break
    return {"sampled_starting_programs": attempted, "failed_starting_programs": tested,
            "policies": rows, "local_example": witness}


@torch.inference_mode()
def one_token_oracle(model, count):
    report = defaultdict(lambda: {"episodes": 0, "pass": 0, "one_token_neighbors": 0})
    for index in range(count):
        spec = FRESH[index % len(FRESH)]
        fixture = Fixture(challenge(SEED + index, spec))
        body, result = model.program(initial_state(model, fixture), 0, torch.Generator())
        group = report[spec.name]
        group["episodes"] += 1
        found = False
        for site in sites(body)[1:]:
            old = body[site.start]
            old_children = RULES[site.kind][old]
            prefix = Prefix(site.kind, site.end - site.start, scope=site.scope, depth=site.depth)
            for token in prefix.allowed():
                if token == old or RULES[site.kind][token] != old_children:
                    continue
                updated = (*body[:site.start], token, *body[site.start + 1:])
                check = fixture.test((updated, result), hidden=True)
                group["one_token_neighbors"] += 1
                found |= check.passed == check.total
        group["pass"] += found
    return dict(report)


def controls(args):
    model, _ = load(args.checkpoint)
    report = {"public_budget": args.budget,
              "failed_known_programs": repair_control(model, args.examples, args.budget),
              "fresh_one_token_oracle": one_token_oracle(model, args.examples)}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


def baseline(args):
    model, _ = load(args.base)
    rows = {split: assess_oracle(model, specs, args.examples, args.samples)
            for split, specs in (("fresh", FRESH), ("v5_development", DEV))}
    report = {"samples_per_episode": args.samples, "rows": rows}
    print(json.dumps(report), flush=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate(args):
    model, training = load(args.checkpoint)
    report = {"parameters": sum(p.numel() for p in model.parameters()), "training": training,
              "split_audit": audit(), "public_budget": args.budget, "oracle_samples": args.samples, "splits": {}}
    control = tuple(TRAINING[index] for index in (70, 100, 200, 300))
    for split, specs in (("fresh", FRESH), ("v5_development", DEV), ("training_programs_new_inputs", control)):
        row = {"oracle": assess_oracle(model, specs, args.examples, args.samples),
               "policies": assess_search(model, specs, args.examples, args.budget)}
        print(json.dumps({split: row}), flush=True)
        report["splits"][split] = row
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def demo(args):
    model, _ = load(args.checkpoint)
    if args.control_example:
        controls = json.loads(Path(args.control_example).read_text(encoding="utf-8"))
        witness = controls["failed_known_programs"]["local_example"]
        if witness is None:
            raise ValueError("The control report contains no successful local edit")
        name, task_seed, search_seed = (witness[key] for key in ("program", "task_seed", "search_seed"))
        starting = tuple(tuple(Node(token) for token in part) for part in witness["starting"])
    else:
        name, task_seed, search_seed = args.program, args.task_seed, args.task_seed
        starting = None
    spec = {spec.name: spec for spec in (*FRESH, *DEV, *TRAINING)}[name]
    fixture = Fixture(challenge(task_seed, spec))
    selected, history, passed = search(model, fixture, args.strategy, args.budget, search_seed, starting=starting)
    print(f"[task] {fixture.task.instruction}")
    for index, (candidate, report, site) in enumerate(history):
        edit = f"subtree at {site}" if site is not None else "full program"
        print(f"[candidate {index + 1}, {edit}] {' '.join(node.name for node in candidate[0])}")
        print(f"[public] {report}")
    with tempfile.TemporaryDirectory(prefix="recurrent-v6-") as directory:
        text, report, preserved = materialize(fixture, selected, directory)
    print(text)
    print(f"[hidden] {report} Other functions preserved: {preserved}.")
    return 0 if passed and preserved else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("train", train), ("baseline", baseline), ("evaluate", evaluate), ("controls", controls), ("demo", demo)):
        group = subcommands.add_parser(name)
        group.add_argument("--checkpoint", default="controller.pt")
        group.set_defaults(run=run)
        if name in ("train", "baseline"):
            group.add_argument("--base", default=str(CHECKPOINT))
        if name == "train":
            group.add_argument("--examples", type=int, default=4096)
            group.add_argument("--mine", type=int, default=640)
            group.add_argument("--epochs", type=int, default=9)
            group.add_argument("--batch-size", type=int, default=96)
            group.add_argument("--seed", type=int, default=42)
        if name in ("baseline", "evaluate"):
            group.add_argument("--examples", type=int, default=64)
            group.add_argument("--samples", type=int, default=16)
            group.add_argument("--output", default="baseline.json" if name == "baseline" else "results.json")
        if name == "controls":
            group.add_argument("--examples", type=int, default=64)
            group.add_argument("--output", default="controls.json")
        if name in ("evaluate", "controls", "demo"):
            group.add_argument("--budget", type=int, default=8)
        if name == "demo":
            group.add_argument("--strategy", choices=("full", "local"), default="local")
            group.add_argument("--program", default="prefix_peak")
            group.add_argument("--task-seed", type=int, default=SEED)
            group.add_argument("--control-example", help="Replay the successful local example from a controls report")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
