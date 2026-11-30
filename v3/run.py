"""Train a bounded AST policy on synthetic Python edits."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

# Both experiments share the v2 event runtime and fixture repository.
V2 = Path(__file__).resolve().parents[1] / "v2"
sys.path.insert(0, str(V2))
from experiment import benchmark, demo as run_demo, episode  # noqa: E402
from fixtures import Action  # noqa: E402

from grammar import INNER_NODES, OUTER_NODES, Node
from policy import TreeController, apply_tree
from tasks import encode_event, encode_tree, make_task


VALIDATION_SEED = 100_000
TEST_SEED = 200_000
SPLITS = ("names", "paraphrase", "composition")


def dataset(count):
    tasks = [make_task(seed, "augmented") for seed in range(count)]
    rows = [episode(task, encode_patch=encode_tree, encode_event=encode_event) for task in tasks]
    fields = zip(*(zip(*row, strict=True) for row in rows), strict=True)
    return (*[torch.tensor(field) for field in fields], torch.tensor([task.shape for task in tasks]))


def loss_for_batch(model, events, tokens, actions, text, intents, shape):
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
    loss += F.cross_entropy(model.shapes(patch_state), shape[:, None].expand_as(patch)[patch])
    trees = text[patch][:, :OUTER_NODES + INNER_NODES]
    outer, inner = trees.split((OUTER_NODES, INNER_NODES), dim=-1)
    tree_loss = 0.0
    for context, labels in zip(model.tree_contexts(patch_state), (outer, inner), strict=True):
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
        apply_tree=apply_tree, encode_event=encode_event,
    )


def train(args):
    torch.manual_seed(args.seed)
    model = TreeController()
    previous = torch.load(args.base, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(previous["model"], strict=False)
    assert not unexpected and all(
        key.startswith(("shape_tokens.", "outer_init.", "inner_init.", "production_embedding.", "tree_decoder.", "productions."))
        for key in missing
    )
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    fields = dataset(args.examples)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    best = (-1, float("-inf"))
    for epoch in range(args.epochs):
        model.train()
        losses = []
        tree_losses = []
        for batch in torch.randperm(args.examples).split(args.batch_size):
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
                "model": model.state_dict(), "seed": args.seed, "training_examples": args.examples,
                "epochs_trained": epoch + 1, "validation": validation,
            }, args.checkpoint)
        print(f"epoch={epoch + 1} loss={mean:.5f} tree_loss={sum(tree_losses)/len(tree_losses):.5f} "
              f"validation={rating[0]}/48", flush=True)


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = TreeController()
    model.load_state_dict(checkpoint.pop("model"))
    return model.eval(), checkpoint


@torch.inference_mode()
def grammar_probe(model, count, split):
    """Compare grammar completion from the same recurrent states and logits."""
    existing = model.training
    model.eval()
    row = {"patch_states": 0, "constrained": 0, "unconstrained": 0}
    for seed in range(TEST_SEED, TEST_SEED + count):
        task = make_task(seed, split)
        state = model.initial_state(1)
        for event, tokens, actions, _, _ in episode(task, encode_patch=encode_tree, encode_event=encode_event):
            state = model.observe(state, torch.tensor([event]), torch.tensor([tokens]))
            if actions[0] != Action.PATCH:
                continue
            row["patch_states"] += 1
            for key, constrained in (("constrained", True), ("unconstrained", False)):
                try:
                    model.generate_tree(state, constrained=constrained)
                except ValueError:
                    continue
                row[key] += 1
    model.train(existing)
    return row


def evaluate(args):
    model, training = load(args.checkpoint)
    rows = []
    settings = [(split, False) for split in SPLITS] + [("names", True)]
    for split, reset in settings:
        row = assess(model, split, args.examples, TEST_SEED, reset=reset)
        rows.append(row)
        print(json.dumps(row), flush=True)
    probe = grammar_probe(model, args.examples, "composition")
    print(f"grammar_probe={json.dumps(probe)}", flush=True)
    report = {"parameters": sum(p.numel() for p in model.parameters()), "training": training,
              "runs": rows, "grammar_probe": probe}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def demo(args):
    return run_demo(
        args, load_model=load, task_factory=make_task, apply_tree=apply_tree, encode_event=encode_event,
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
            command.add_argument("--base", default=str(V2 / "controller.pt"))
            command.add_argument("--examples", type=int, default=4096)
            command.add_argument("--epochs", type=int, default=8)
            command.add_argument("--batch-size", type=int, default=96)
            command.add_argument("--seed", type=int, default=42)
        elif name == "evaluate":
            command.add_argument("--examples", type=int, default=256)
            command.add_argument("--output", default="results.json")
        else:
            command.add_argument("--task-seed", type=int, default=200_028)
            command.add_argument("--split", choices=SPLITS, default="composition")
            command.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
