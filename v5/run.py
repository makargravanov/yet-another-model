"""Train and evaluate algorithm-level composition and test feedback."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile
import time

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v2"))
from controller import Controller  # noqa: E402
from fixtures import Action  # noqa: E402

from environment import episode, rollout
from grammar import Node
from policy import ProgramController
from tasks import COMBINATIONS, WITHHELD, make_task, split_audit


TEST_SEED = 200_000
VALIDATION_SEED = 100_000
SPLITS = ("seen", "composition", "algorithm", "diagnostic", "recovery")


def dataset(count, split):
    rows = [
        episode(
            make_task(seed, split),
            recovery=split == "train_mixed" and seed % 4 == 0,
            masked=seed % 11 == 0,
        )
        for seed in range(count)
    ]
    fields = zip(*(zip(*row, strict=True) for row in rows), strict=True)
    return tuple(torch.tensor(field) for field in fields)


def loss_for_batch(model, events, tokens, actions, bodies, results):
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
    tree_loss = 0.0
    for context, labels in zip(model.contexts(states[patch]), (bodies[patch], results[patch]), strict=True):
        length = int(labels.ne(Node.PAD).sum(dim=-1).max())
        labels = labels[:, :length]
        scores = model.teacher(context, labels)
        tree_loss += F.cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=Node.PAD)
    return loss + 2 * tree_loss, tree_loss


def assess(model, split, count, seed, *, feedback=True):
    totals = {key: 0 for key in ("success", "code_pass", "first_patch_pass", "patch_count", "rejected",
                                 "failed_tests", "actions", "injected")}
    by_algorithm = defaultdict(lambda: {"episodes": 0, "success": 0, "first_patch_pass": 0})
    started = time.perf_counter()
    for index in range(count):
        if split in ("diagnostic", "diagnostic_same_expected"):
            variant = index % 2
            size = 2 - variant if split == "diagnostic_same_expected" else None
            task = make_task(seed + index // 2, "diagnostic", variant=variant, probe_size=size)
        elif split in ("composition", "algorithm"):
            held_out = COMBINATIONS if split == "composition" else WITHHELD
            task = make_task(seed + index, split, scenario=held_out[index % len(held_out)])
        else:
            task = make_task(seed + index, "seen" if split == "recovery" else split)
        with tempfile.TemporaryDirectory(prefix="recurrent-v5-") as directory:
            result = rollout(model, task, directory, feedback=feedback, corrupt=split == "recovery")
        for key in totals:
            totals[key] += result[key]
        group = by_algorithm[f"{task.body}/{task.result}"]
        group["episodes"] += 1
        for key in ("success", "first_patch_pass"):
            group[key] += result[key]
    return {"split": split, "seed": seed, "episodes": count, "feedback": feedback, **totals,
            "by_algorithm": dict(by_algorithm), "seconds": round(time.perf_counter() - started, 3)}


def train(args):
    print(f"audited_holdouts={len(split_audit()['withheld'])}", flush=True)
    torch.manual_seed(args.seed)
    model = ProgramController()
    v4 = torch.load(args.base, map_location="cpu", weights_only=True)["model"]
    core = Controller().state_dict()
    model.load_state_dict({key: v4[key] for key in core}, strict=False)
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    easy = dataset(args.easy_examples, "train_easy")
    mixed = dataset(args.examples, "train_mixed")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    best = (-1, float("-inf"))
    for epoch in range(args.epochs):
        model.train()
        stage = "easy" if epoch < args.easy_epochs else "mixed"
        fields = easy if stage == "easy" else mixed
        losses, tree_losses = [], []
        for batch in torch.randperm(fields[0].shape[0]).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss, tree = loss_for_batch(model, *(field[batch] for field in fields))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
            tree_losses.append(tree.item())
        mean = sum(losses) / len(losses)
        model.eval()
        validation = assess(model, "validation", 48, VALIDATION_SEED)
        diagnostic = assess(model, "diagnostic", 24, VALIDATION_SEED)
        rating = (validation["success"] + diagnostic["first_patch_pass"], -mean)
        if rating > best:
            best = rating
            torch.save({
                "model": model.state_dict(), "seed": args.seed, "epochs_trained": epoch + 1,
                "training_examples": args.examples, "easy_examples": args.easy_examples,
                "easy_epochs": args.easy_epochs, "validation": validation,
                "diagnostic_validation": diagnostic,
            }, args.checkpoint)
        print(f"epoch={epoch + 1} stage={stage} loss={mean:.5f} tree={sum(tree_losses)/len(tree_losses):.5f} "
              f"validation={validation['success']}/48 diagnostic={diagnostic['first_patch_pass']}/24", flush=True)


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = ProgramController()
    model.load_state_dict(checkpoint.pop("model"))
    return model.eval(), checkpoint


def evaluate(args):
    model, training = load(args.checkpoint)
    rows = []
    settings = [(split, True) for split in SPLITS] + [
        ("diagnostic", False), ("diagnostic_same_expected", True),
        ("diagnostic_same_expected", False), ("recovery", False),
    ]
    for split, feedback in settings:
        row = assess(model, split, args.examples, TEST_SEED, feedback=feedback)
        rows.append(row)
        print(json.dumps({key: value for key, value in row.items() if key != "by_algorithm"}), flush=True)
    audit = split_audit()
    sampled = set()
    for split, field in (("train_easy", "easy_examples"), ("train_mixed", "training_examples")):
        for seed in range(training[field]):
            task = make_task(seed, split)
            sampled.add((task.body, task.result))
    audit["sampled_training_programs"] = len(sampled)
    assert sampled.isdisjoint((*COMBINATIONS, *WITHHELD))
    report = {"parameters": sum(p.numel() for p in model.parameters()), "training": training,
              "split_audit": audit, "runs": rows}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def demo(args):
    model, _ = load(args.checkpoint)
    task = make_task(args.task_seed, "seen" if args.split == "recovery" else args.split,
                     variant=args.variant, probe_size=args.probe_size)
    with tempfile.TemporaryDirectory(prefix="recurrent-v5-demo-") as directory:
        result = rollout(model, task, directory, feedback=not args.mask_feedback, corrupt=args.split == "recovery")
    print(f"[scenario] {task.body}/{task.result}")
    print("\n".join(result["history"]))
    print(f"[hidden tests] {result['report']}")
    print(result["diff"], end="")
    return 0 if result["success"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("train", train), ("evaluate", evaluate), ("demo", demo)):
        command = subcommands.add_parser(name)
        command.add_argument("--checkpoint", default="controller.pt")
        command.set_defaults(run=run)
        if name == "train":
            command.add_argument("--base", default=str(ROOT / "v4" / "controller.pt"))
            command.add_argument("--examples", type=int, default=6144)
            command.add_argument("--easy-examples", type=int, default=3072)
            command.add_argument("--easy-epochs", type=int, default=2)
            command.add_argument("--epochs", type=int, default=10)
            command.add_argument("--batch-size", type=int, default=96)
            command.add_argument("--seed", type=int, default=42)
        elif name == "evaluate":
            command.add_argument("--examples", type=int, default=256)
            command.add_argument("--output", default="results.json")
        else:
            command.add_argument("--task-seed", type=int, default=200_000)
            command.add_argument("--split", choices=SPLITS, default="composition")
            command.add_argument("--variant", type=int, choices=(0, 1))
            command.add_argument("--probe-size", type=int, choices=(1, 2, 3))
            command.add_argument("--mask-feedback", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
