"""Train and ablate access to executable public test source."""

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
for version in ("v2", "v5", "v6", "v7"):
    sys.path.insert(0, str(ROOT / version))
from editor import EditController  # noqa: E402
from fixtures import original_source  # noqa: E402
from grammar import Node  # noqa: E402
from scan_data import audit, make_catalog, matched_pairs  # noqa: E402

from test_data import ACCESS, heldout_programs, make_scenario, pair_for_seed
from tools_runtime import Action, episode, rollout


BASE = ROOT / "v7" / "ast.pt"
TEST_SEED = 400_000


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = EditController()
    model.load_state_dict(checkpoint.pop("model"))
    return model.eval(), checkpoint


def dataset(catalog, scans, pairs, count, seed):
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        access = ACCESS[0] if index % 13 == 0 else ACCESS[1 + index % 2]
        pair = None
        if index % 3 == 0:
            pair = rng.choice(pairs)
            spec = pair[rng.randrange(2)]
        else:
            spec = rng.choice(scans if index % 2 else catalog)
        should_read = bool(pair) or index % 7 != 0
        scenario = make_scenario(index, spec, access, pair=pair, split="train", should_read=should_read)
        rows.append(episode(scenario, repair=index % 5 == 0))
    fields = zip(*(zip(*row, strict=True) for row in rows), strict=True)
    return tuple(torch.tensor(field) for field in fields)


def sequence_loss(model, context, labels):
    length = int(labels.ne(Node.PAD).sum(dim=-1).max())
    labels = labels[:, :length]
    scores = model.teacher(context, labels)
    return F.cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=Node.PAD)


def batch_loss(model, events, tokens, actions, body, result):
    state = model.initial_state(tokens.shape[0])
    states = []
    for index in range(tokens.shape[1]):
        state = model.observe(state, events[:, index], tokens[:, index])
        states.append(state)
    states = torch.stack(states, dim=1)
    loss = 0.0
    for index, scores in enumerate(model.decisions(states)):
        labels = actions[..., index].flatten()
        loss += F.cross_entropy(scores.flatten(0, 1), labels, ignore_index=-1, reduction="sum") / labels.ne(-1).sum().clamp_min(1)
    patch = actions[..., 0].eq(Action.PATCH)
    body_context, result_context = model.contexts(states[patch])
    trees = sequence_loss(model, body_context, body[patch]) + sequence_loss(model, result_context, result[patch])
    return loss + 2 * trees, trees


@torch.inference_mode()
def validate(model, scans, pairs, count=32):
    totals = {"success": 0, "first_patch_correct": 0, "read_before_patch": 0, "episodes": count}
    for index in range(count):
        seed = 120_000 + index
        if index % 2:
            pair = pair_for_seed(pairs, seed)
            scenario = make_scenario(seed, pair[index // 2 % 2], "explained", pair=pair, split="validation")
        else:
            scenario = make_scenario(seed, scans[index * 7 % len(scans)], "code", split="validation")
        with tempfile.TemporaryDirectory(prefix="recurrent-v9-validation-") as directory:
            result = rollout(model, scenario, directory)
        for key in ("success", "first_patch_correct", "read_before_patch"):
            totals[key] += result[key]
    return totals


def train(args):
    torch.manual_seed(args.seed)
    catalog, scans = make_catalog()
    pairs = matched_pairs(scans)
    model, _ = load(args.base)
    print(f"parameters={sum(p.numel() for p in model.parameters()):,} matched_orders={len(pairs)}", flush=True)
    dataset_tensors = dataset(catalog, scans, pairs, args.examples, args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.01)
    best = (-1, -1, float("-inf"))
    for epoch in range(args.epochs):
        model.train()
        losses, tree_losses = [], []
        for batch in torch.randperm(args.examples).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss, tree = batch_loss(model, *(field[batch] for field in dataset_tensors))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
            tree_losses.append(tree.item())
        mean = sum(losses) / len(losses)
        model.eval()
        validation = validate(model, scans, pairs)
        rank = (validation["success"], validation["first_patch_correct"], -mean)
        if rank > best:
            best = rank
            torch.save({
                "model": model.state_dict(), "seed": args.seed, "epochs_trained": epoch + 1,
                "examples": args.examples, "validation": validation,
            }, args.checkpoint)
        print(f"epoch={epoch+1} loss={mean:.5f} tree={sum(tree_losses)/len(tree_losses):.5f} "
              f"validation={rank[0]}/32 first={rank[1]}/32", flush=True)


def counter():
    return {"episodes": 0, "success": 0, "first_patch_correct": 0, "read_before_patch": 0,
            "read_after_failure": 0, "finished": 0, "tested_final": 0, "rejected": 0, "calls": defaultdict(int)}


def collect(row, result):
    row["episodes"] += 1
    for key in ("success", "first_patch_correct", "read_before_patch", "read_after_failure",
                "finished", "tested_final", "rejected"):
        row[key] += result[key]
    for name, count in result["calls"].items():
        row["calls"][name] += count


def execute(model, scenario, *, capture=False, inject_failure=False):
    with tempfile.TemporaryDirectory(prefix="recurrent-v9-") as directory:
        return rollout(model, scenario, directory, capture=capture, inject_failure=inject_failure)


def choose_pair(pairs, seed):
    pair = pair_for_seed(pairs, seed)
    if pair[0].goal == pair[1].goal:
        raise ValueError("The pair must contain before and after variants")
    return pair


def paired_scenarios(seed, pair, access):
    scenarios = [make_scenario(seed, spec, access, pair=pair) for spec in pair]
    first, second = scenarios
    assert first.task.instruction == second.task.instruction
    assert original_source(first.task, first.task.file) == original_source(second.task, second.task.file)
    assert first.tests != second.tests
    assert [(a, b) for a, b, _ in first.public] == [(a, b) for a, b, _ in second.public]
    if access == "masked":
        assert first.test_source == second.test_source
    return scenarios


def evaluate(args):
    catalog, scans = make_catalog()
    pairs = matched_pairs(scans)
    model, training = load(args.checkpoint)
    report = {"parameters": sum(p.numel() for p in model.parameters()), "training": training,
              "extra_hidden_cases_per_novel_episode": 160,
              "split_audit": audit(catalog, scans), "runs": {}}
    for access in ACCESS:
        diagnostic = counter()
        both_first = both_final = 0
        for index in range(args.pairs):
            seed = TEST_SEED + index
            pair = choose_pair(pairs, seed)
            results = [execute(model, scenario) for scenario in paired_scenarios(seed, pair, access)]
            for result in results:
                collect(diagnostic, result)
            both_first += all(result["first_patch_correct"] for result in results)
            both_final += all(result["success"] for result in results)
        diagnostic.update(pairs=args.pairs, both_first=both_first, both_final=both_final)
        groups = {}
        for label, focused in (("novel", False), ("novel_focused", True)):
            novel = defaultdict(counter)
            for index, spec in enumerate(heldout_programs()):
                for sample in range(args.examples):
                    scenario = make_scenario(
                        TEST_SEED + 10_000 + index * 1000 + sample, spec, access,
                        focused=focused, extra_hidden=160,
                    )
                    collect(novel[spec.name], execute(model, scenario))
            groups[label] = dict(novel)
        recovery = counter()
        for index in range(args.examples * 2):
            spec = scans[(index * 7) % len(scans)]
            scenario = make_scenario(TEST_SEED + 15_000 + index, spec, access, should_read=False)
            collect(recovery, execute(model, scenario, inject_failure=True))
        row = {"diagnostic": diagnostic, **groups, "recovery": recovery}
        report["runs"][access] = row
        print(json.dumps({access: row}), flush=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def demo(args):
    _, scans = make_catalog()
    pairs = matched_pairs(scans)
    model, _ = load(args.checkpoint)
    if args.program == "pair":
        pair = choose_pair(pairs, args.seed)
        scenarios = paired_scenarios(args.seed, pair, args.access)
    elif args.program == "recovery":
        scenarios = [make_scenario(args.seed, scans[0], args.access, should_read=False)]
    else:
        specs = {spec.name: spec for spec in heldout_programs()}
        scenarios = [make_scenario(args.seed, specs[args.program], args.access,
                                   focused=args.focused, extra_hidden=160)]
    ok = True
    for scenario in scenarios:
        result = execute(model, scenario, capture=True,
                         inject_failure=args.inject_failure or args.program == "recovery")
        print(f"[scenario] {scenario.task.program.name}")
        print("\n".join(result["history"]))
        print(f"[hidden] {result['hidden_report']}. Passed and finished: {result['success']}.")
        ok &= result["success"]
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("train", train), ("evaluate", evaluate), ("demo", demo)):
        group = subcommands.add_parser(name)
        group.add_argument("--checkpoint", default="controller.pt")
        group.set_defaults(run=run)
        if name == "train":
            group.add_argument("--base", default=str(BASE))
            group.add_argument("--examples", type=int, default=6144)
            group.add_argument("--epochs", type=int, default=9)
            group.add_argument("--batch-size", type=int, default=96)
            group.add_argument("--seed", type=int, default=42)
        elif name == "evaluate":
            group.add_argument("--examples", type=int, default=8)
            group.add_argument("--pairs", type=int, default=32)
            group.add_argument("--output", default="results.json")
        else:
            group.add_argument("--program", choices=("pair", "recovery", *(spec.name for spec in heldout_programs())), default="pair")
            group.add_argument("--access", choices=ACCESS, default="explained")
            group.add_argument("--seed", type=int, default=TEST_SEED)
            group.add_argument("--inject-failure", action="store_true")
            group.add_argument("--focused", action="store_true", help="Use purpose-written public cases for a held-out task")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
