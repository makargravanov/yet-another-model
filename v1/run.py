"""Train, benchmark and demonstrate the recurrent coding controller."""

import argparse
from dataclasses import replace
import difflib
import json
from pathlib import Path
import tempfile
import time

import torch
from torch.nn import functional as F

from model import Controller, tokenize
from tasks import Action, Decision, Event, FILES, Repository, generate_task


IGNORE = (-1, -1, -1, -1)
TRAIN_SEED = 0
VALIDATION_SEED = 100_000
TEST_SEED = 200_000
TOOL_BUDGET = 14


def teacher_episode(task):
    repo = Repository(task)
    episode = []

    def step(event, message, decision=None):
        episode.append((event, tokenize(message), decision.labels() if decision else IGNORE))

    step(Event.TASK, task.instruction, Decision(Action.READ, task.file))
    step(Event.SOURCE, repo.read(task.file), Decision(Action.TEST))
    passed, failure = repo.check()
    assert not passed
    initial_patch = Decision(Action.PATCH, task.file, task.slot, task.operator_for(False))
    step(Event.TEST, failure, initial_patch)
    step(Event.PATCH, repo.patch(initial_patch.file, initial_patch.slot, initial_patch.operator), Decision(Action.TEST))
    passed, report = repo.check()
    assert passed
    step(Event.TEST, report)

    repo.reviewed = True
    if task.review_switch:
        update = Decision(Action.PATCH, task.file, task.slot, task.operator_for(True))
        step(Event.REVIEW, task.review, update)
        step(Event.PATCH, repo.patch(update.file, update.slot, update.operator), Decision(Action.TEST))
        passed, report = repo.check()
        assert passed
        step(Event.TEST, report, Decision(Action.FINISH))
    else:
        step(Event.REVIEW, task.review, Decision(Action.TEST))
        passed, report = repo.check()
        assert passed
        step(Event.TEST, report, Decision(Action.FINISH))
        step(Event.TEST, "")
    return episode


def make_dataset(count, seed):
    episodes = [teacher_episode(generate_task(seed + i)) for i in range(count)]
    fields = zip(*(zip(*episode, strict=True) for episode in episodes), strict=True)
    return tuple(torch.tensor(field) for field in fields)


def logits_for_episode(model, events, tokens, steps):
    state = model.initial_state(tokens.shape[0])
    outputs = []
    for index in range(tokens.shape[1]):
        state = model.observe(state, events[:, index], tokens[:, index])
        state = model.refine(state, steps)
        outputs.append(model.decisions(state))
    return tuple(torch.stack(head, dim=1) for head in zip(*outputs, strict=True))


def batch_loss(model, events, tokens, targets, steps):
    heads = logits_for_episode(model, events, tokens, steps)
    losses = []
    for index, logits in enumerate(heads):
        labels = targets[:, :, index].flatten()
        total = F.cross_entropy(logits.flatten(0, 1), labels, ignore_index=-1, reduction="sum")
        losses.append(total / labels.ne(-1).sum().clamp_min(1))
    return sum(losses)


def act(model, state):
    action, file, slot, operator = (int(logits.argmax(dim=-1).item()) for logits in model.decisions(state))
    return Decision(Action(action), file, slot, operator)


@torch.inference_mode()
def rollout(
    model, task, directory=None, *, steps=2, reset_before_review=False,
    replay_history=False, review_steps=None, review=None,
):
    repo = Repository(task, directory)
    state = model.initial_state(1)
    timeline = []
    tool_calls = 0
    encoded_events = {event.name.lower(): 0 for event in Event}
    history = []

    def update(kind, message):
        nonlocal state
        encoded_events[kind.name.lower()] += 1
        state = model.observe(state, torch.tensor([kind]), torch.tensor([tokenize(message)]))
        depth = review_steps if kind == Event.REVIEW and review_steps is not None else steps
        state = model.refine(state, depth)

    def observe(kind, message):
        nonlocal state
        timeline.append({"event": kind.name.lower(), "message": message})
        if replay_history:
            history.append((kind, message))
            state = model.initial_state(1)
            for old_kind, old_message in history:
                update(old_kind, old_message)
        else:
            update(kind, message)

    observe(Event.TASK, task.instruction)
    first_pass = False
    finished = False
    start = time.perf_counter()
    for _ in range(TOOL_BUDGET):
        decision = act(model, state)
        timeline.append({"action": decision.describe()})
        if decision.action == Action.FINISH:
            finished = True
            break
        tool_calls += 1
        if decision.action == Action.READ:
            observe(Event.SOURCE, repo.read(decision.file))
        elif decision.action == Action.PATCH:
            observe(Event.PATCH, repo.patch(decision.file, decision.slot, decision.operator))
        else:
            passed, report = repo.check()
            observe(Event.TEST, report)
            if passed and not first_pass:
                first_pass = True
                if review is not None:
                    repo.task = replace(repo.task, review_switch=review(tuple(timeline)))
                repo.reviewed = True
                if reset_before_review:
                    state = model.initial_state(1)
                observe(Event.REVIEW, repo.task.review)

    hidden_pass, hidden_report = repo.check(hidden=True)
    return {
        "success": finished and first_pass and hidden_pass,
        "public_pass_before_review": first_pass,
        "hidden_pass": hidden_pass,
        "hidden_report": hidden_report,
        "finished": finished,
        "tool_calls": tool_calls,
        "encoded_events": encoded_events,
        "seconds": time.perf_counter() - start,
        "timeline": timeline,
        "final_sources": {name: repo.read(index) for index, name in enumerate(FILES)},
    }


@torch.inference_mode()
def benchmark(
    model, count, seed, split, steps, *, reset=False, use_disk=False,
    replay_history=False, review_steps=None,
):
    totals = {"success": 0, "public_pass_before_review": 0, "hidden_pass": 0, "finished": 0, "tool_calls": 0}
    paired = {"keep": {"success": 0, "total": 0}, "switch": {"success": 0, "total": 0}}
    successful_pairs = 0
    encoded_events = {event.name.lower(): 0 for event in Event}
    start = time.perf_counter()
    for index in range(count):
        task = generate_task(seed + index, split=split)
        pair_succeeded = True
        for switch in (False, True):
            task = replace(task, review_switch=switch)
            if use_disk:
                with tempfile.TemporaryDirectory(prefix="recurrent-code-") as directory:
                    result = rollout(
                        model, task, directory, steps=steps, reset_before_review=reset,
                        replay_history=replay_history, review_steps=review_steps,
                    )
            else:
                result = rollout(
                    model, task, steps=steps, reset_before_review=reset,
                    replay_history=replay_history, review_steps=review_steps,
                )
            for key in totals:
                totals[key] += result[key]
            group = paired["switch" if switch else "keep"]
            group["success"] += result["success"]
            group["total"] += 1
            pair_succeeded &= result["success"]
            for event, total in result["encoded_events"].items():
                encoded_events[event] += total
        successful_pairs += pair_succeeded
    return {
        "steps": steps, "reset_before_review": reset, "split": split, "seed": seed,
        "replay_history": replay_history, "review_steps": review_steps,
        "episodes": 2 * count, **totals, **paired,
        "successful_pairs": successful_pairs, "encoded_events": encoded_events,
        "seconds": round(time.perf_counter() - start, 3),
    }


def train(args):
    torch.manual_seed(args.seed)
    model = Controller()
    print(f"parameters={sum(parameter.numel() for parameter in model.parameters()):,}", flush=True)
    events, tokens, labels = make_dataset(args.examples, TRAIN_SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    best = (-1, -1)
    for epoch in range(args.epochs):
        model.train()
        batch_losses = []
        batches = torch.randperm(args.examples).split(args.batch_size)
        for batch in batches:
            steps = (1, 2, 4)[int(torch.randint(3, ()).item())]
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, events[batch], tokens[batch], labels[batch], steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            batch_losses.append(loss.item())
        model.eval()
        validation = benchmark(model, 48, VALIDATION_SEED, "familiar", steps=2)
        rating = (validation["success"], validation["public_pass_before_review"])
        if rating > best:
            best = rating
            torch.save({
                "state_dict": model.state_dict(), "seed": args.seed, "examples": args.examples,
                "epochs_trained": epoch + 1, "validation": validation,
            }, args.checkpoint)
        print(f"epoch={epoch + 1} loss={sum(batch_losses) / len(batch_losses):.4f} validation={rating[0]}/96", flush=True)


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Controller()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def evaluate(args):
    model, checkpoint = load(args.checkpoint)
    report = {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training": {key: value for key, value in checkpoint.items() if key != "state_dict"},
        "runs": [],
    }
    settings = [
        (split, steps, {})
        for split in ("familiar", "heldout") for steps in (1, 2, 4)
    ]
    settings += [
        ("heldout", 2, {"reset": True}),
        ("familiar", 2, {"reset": True}),
        ("heldout", 2, {"replay_history": True}),
        ("heldout", 2, {"review_steps": 1}),
        ("heldout", 2, {"review_steps": 4}),
    ]
    for split, steps, options in settings:
        result = benchmark(model, args.examples, TEST_SEED, split, steps, use_disk=True, **options)
        report["runs"].append(result)
        print(json.dumps(result), flush=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def demo(args):
    model, _ = load(args.checkpoint)
    task = replace(generate_task(args.task_seed, split="heldout"), review_switch=True)
    original = Repository(task)
    shown = 0

    def print_timeline(timeline):
        nonlocal shown
        for entry in timeline[shown:]:
            if "action" in entry:
                print(f">>> {entry['action']}")
            else:
                print(f"[{entry['event']}] {entry['message'].rstrip()}")
        shown = len(timeline)

    def ask_review(timeline):
        print_timeline(timeline)
        while True:
            choice = input("Keep the current mode or switch? [keep/switch] ").strip().lower()
            if choice in ("keep", "switch"):
                return choice == "switch"

    with tempfile.TemporaryDirectory(prefix="recurrent-code-demo-") as directory:
        result = rollout(model, task, directory, steps=args.steps, review=ask_review if args.interactive else None)
    print_timeline(result["timeline"])
    print(f"[hidden tests] {result['hidden_report']}")
    for index, name in enumerate(FILES):
        difference = difflib.unified_diff(
            original.read(index).splitlines(keepends=True),
            result["final_sources"][name].splitlines(keepends=True),
            fromfile=f"a/{name}", tofile=f"b/{name}",
        )
        print("".join(difference), end="")
    return 0 if result["success"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subcommands = parser.add_subparsers(dest="command", required=True)
    defaults = {"train": train, "evaluate": evaluate, "demo": demo}
    for name, run in defaults.items():
        command = subcommands.add_parser(name)
        command.add_argument("--checkpoint", default="controller.pt")
        command.set_defaults(run=run)
        if name == "train":
            command.add_argument("--examples", type=int, default=4096)
            command.add_argument("--epochs", type=int, default=12)
            command.add_argument("--batch-size", type=int, default=128)
            command.add_argument("--seed", type=int, default=42)
        elif name == "evaluate":
            command.add_argument("--examples", type=int, default=256, help="repository fixtures per benchmark setting")
            command.add_argument("--report", default="results.json")
        else:
            command.add_argument("--task-seed", type=int, default=TEST_SEED)
            command.add_argument("--steps", type=int, default=2)
            command.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
