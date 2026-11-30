"""Train and test grammar-constrained loop synthesis."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v2"))
from controller import Controller  # noqa: E402
from experiment import benchmark, demo as run_demo, episode  # noqa: E402
from fixtures import Action  # noqa: E402

from grammar import INNER_SIZE, OUTER_SIZE, Node
from policy import LoopController, apply_tree
from tasks import encode_event, encode_tree, make_task, recover_episode


TEST_SEED = 200_000
VALIDATION_SEED = 100_000
SPLITS = ("names", "paraphrase", "fresh_wording", "composition", "recovery", "long")


def dataset(count, split, start=0):
    tasks = [make_task(seed, split) for seed in range(start, start + count)]
    rows = []
    for index, task in enumerate(tasks):
        trajectory = episode(task, encode_patch=encode_tree, encode_event=encode_event)
        if split in ("mixed", "varied") and index % 4 == 0:
            trajectory = recover_episode(trajectory)
        else:
            trajectory += [trajectory[-1]] * 2
        rows.append(trajectory)
    fields = zip(*(zip(*row, strict=True) for row in rows), strict=True)
    return (*[torch.tensor(field) for field in fields], torch.tensor([task.filter_id for task in tasks]))


def loss_for_batch(model, events, tokens, actions, text, intents, filters):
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
    patch_state = states[patch]
    for index, scores in enumerate(model.intents(patch_state)):
        loss += F.cross_entropy(scores, intents[patch][:, index])
    loss += F.cross_entropy(model.filters(patch_state), filters[:, None].expand_as(patch)[patch])
    outer, inner = text[patch][:, :OUTER_SIZE + INNER_SIZE].split((OUTER_SIZE, INNER_SIZE), dim=-1)
    tree_loss = 0.0
    for context, labels in zip(model.contexts(patch_state), (outer, inner), strict=True):
        scores = model.tree_teacher(context, labels)
        tree_loss += F.cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=Node.PAD)
    report = actions[..., 0].eq(Action.REPORT)
    if report.any():
        labels = text[report]
        scores = model.decode_teacher(states[report], torch.ones_like(labels[:, 0]), labels)
        loss += F.cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=0)
    return loss + 2 * tree_loss, tree_loss


def assess(model, split, count, seed, *, reset=False):
    return benchmark(
        model, count, split, seed, reset, task_factory=make_task,
        apply_tree=partial(apply_tree, corrupt=split == "recovery"), encode_event=encode_event,
    )


def train(args):
    torch.manual_seed(args.seed)
    model = LoopController()
    if args.resume:
        previous = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(previous["model"])
        metadata = {key: previous[key] for key in ("seed", "training_examples", "easy_examples", "easy_epochs")}
        metadata["wording_examples"] = args.examples
        prior_epochs = previous["epochs_trained"]
        easy_epochs = 0
        split = "varied"
    else:
        previous = torch.load(args.base, map_location="cpu", weights_only=True)["model"]
        core_keys = Controller().state_dict().keys()
        model.load_state_dict({key: previous[key] for key in core_keys}, strict=False)
        metadata = {"seed": args.seed, "training_examples": args.examples,
                    "easy_examples": args.easy_examples, "easy_epochs": args.easy_epochs}
        prior_epochs = 0
        easy_epochs = args.easy_epochs
        split = "mixed"
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    simple = dataset(args.easy_examples, "easy") if easy_epochs else None
    mixed = dataset(args.examples, split, start=16_384 if args.resume else 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    best = (-1, float("-inf"))
    for epoch in range(args.epochs):
        model.train()
        losses = []
        tree_losses = []
        easy = epoch < easy_epochs
        fields = simple if easy else mixed
        for batch in torch.randperm(fields[0].shape[0]).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss, tree_loss = loss_for_batch(model, *(field[batch] for field in fields))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
            tree_losses.append(tree_loss.item())
        mean = sum(losses) / len(losses)
        model.eval()
        validation = assess(model, "validation_names", 48, VALIDATION_SEED)
        rating = (validation["success"], -mean)
        if rating > best:
            best = rating
            torch.save({
                "model": model.state_dict(), **metadata,
                "epochs_trained": prior_epochs + epoch + 1, "validation": validation,
            }, args.checkpoint)
        print(f"epoch={prior_epochs + epoch + 1} stage={'easy' if easy else split} loss={mean:.5f} "
              f"tree_loss={sum(tree_losses)/len(tree_losses):.5f} validation={rating[0]}/48", flush=True)


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = LoopController()
    model.load_state_dict(checkpoint.pop("model"))
    return model.eval(), checkpoint


def evaluate(args):
    model, training = load(args.checkpoint)
    rows = []
    for split, reset in [(kind, False) for kind in SPLITS] + [("names", True)]:
        row = assess(model, split, args.examples, TEST_SEED, reset=reset)
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {"parameters": sum(p.numel() for p in model.parameters()), "training": training, "runs": rows}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def demo(args):
    return run_demo(
        args, load_model=load, task_factory=make_task,
        apply_tree=partial(apply_tree, corrupt=args.split == "recovery"), encode_event=encode_event,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("train", train), ("evaluate", evaluate), ("demo", demo)):
        command = subcommands.add_parser(name)
        command.add_argument("--checkpoint", default="controller.pt")
        command.set_defaults(run=run)
        if name == "train":
            command.add_argument("--base", default=str(ROOT / "v3" / "controller.pt"))
            command.add_argument("--resume", help="Continue from v4 weights on more varied wordings")
            command.add_argument("--examples", type=int, default=6144)
            command.add_argument("--easy-examples", type=int, default=4096)
            command.add_argument("--easy-epochs", type=int, default=2)
            command.add_argument("--epochs", type=int, default=9)
            command.add_argument("--batch-size", type=int, default=96)
            command.add_argument("--seed", type=int, default=42)
        elif name == "evaluate":
            command.add_argument("--examples", type=int, default=256)
            command.add_argument("--output", default="results.json")
        else:
            command.add_argument("--task-seed", type=int, default=200_022)
            command.add_argument("--split", choices=SPLITS, default="composition")
            command.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
