"""Train and evaluate the controller on code edits and optional text output."""

import argparse
from dataclasses import replace
import difflib
import json
from pathlib import Path
import tempfile
import time

import libcst as cst
import torch
from torch.nn import functional as F

from controller import Controller, PAD, target, tokenize
from fixtures import Action, Event, FILES, Repository, generate, original_source


HORIZON = 10
DECODE_LENGTH = 48
TEST_SEED = 200_000
OBSERVED_SPLITS = ("familiar", "names", "heldout", "paraphrase")
REPORT_TARGET = "Updated <function> in <file>."


def episode(task, *, encode_patch=None, encode_event=None):
    rows = []

    def step(event, message, action=-1, file=-1, slot=-1, text=None, reviewed=False):
        if action == Action.PATCH:
            output = encode_patch(task, reviewed) if encode_patch else target(task.patch_target(reviewed))
        else:
            output = target(text) if text is not None else []
        if len(output) > DECODE_LENGTH:
            raise ValueError("Teacher output exceeds sequence budget")
        intent = (task.family, task.operator(reviewed) % 2, task.offset, int(task.named_result))
        tokens = tokenize(message) if encode_event is None else encode_event(event, message)
        rows.append((int(event), tokens, (int(action), file, slot),
                     output + [PAD] * (DECODE_LENGTH - len(output)),
                     intent if action == Action.PATCH else (-1,) * 4))

    public = task.test_cases()
    first_matches = sum(a == task.expected_value(a, b, False) for a, b in public)
    failure = f"Tests failed. {first_matches} of {len(public)} cases passed."
    passed = f"Tests passed. {len(public)} of {len(public)} cases passed."
    step(Event.TASK, task.instruction, Action.READ, task.file)
    step(Event.SOURCE, original_source(task, task.file), Action.TEST)
    step(Event.TEST, failure, Action.PATCH, task.file, task.slot)
    step(Event.PATCH, "Patch written.", Action.TEST)
    step(Event.TEST, passed)
    if task.switch:
        step(Event.REVIEW, task.review, Action.PATCH, task.file, task.slot, reviewed=True)
        step(Event.PATCH, "Patch written.", Action.TEST)
    else:
        step(Event.REVIEW, task.review, Action.TEST)
    if task.report:
        step(Event.TEST, passed, Action.REPORT, task.file, task.slot, REPORT_TARGET)
        step(Event.MESSAGE, "Message emitted.", Action.FINISH)
    else:
        step(Event.TEST, passed, Action.FINISH)
    while len(rows) < HORIZON:
        step(Event.TEST, "")
    return rows


def dataset(count, start):
    rows = [episode(generate(start + i, "augmented")) for i in range(count)]
    fields = zip(*(zip(*row, strict=True) for row in rows), strict=True)
    return tuple(torch.tensor(field) for field in fields)


def loss_for_batch(model, events, tokens, actions, text, intents):
    state = model.initial_state(tokens.shape[0])
    states = []
    for index in range(tokens.shape[1]):
        state = model.observe(state, events[:, index], tokens[:, index])
        states.append(state)
    states = torch.stack(states, dim=1)
    loss = 0
    for index, scores in enumerate(model.decisions(states)):
        labels = actions[..., index].flatten()
        loss += F.cross_entropy(scores.flatten(0, 1), labels, ignore_index=-1, reduction="sum") / labels.ne(-1).sum().clamp_min(1)
    patch = actions[..., 0].eq(Action.PATCH)
    for index, scores in enumerate(model.intents(states[patch])):
        loss += F.cross_entropy(scores, intents[patch][:, index])
    has_text = text[..., 0].ne(PAD)
    mode = actions[..., 0][has_text].eq(Action.REPORT).long()
    labels = text[has_text]
    scores = model.decode_teacher(states[has_text], mode, labels)
    text_loss = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=PAD)
    return loss + 2 * text_loss, text_loss


@torch.inference_mode()
def rollout(model, task, directory, *, reset=False, review=None, apply_tree=None, encode_event=None):
    repo = Repository(task, directory)
    state = model.initial_state(1)
    history = []
    generated = []
    reports = []
    reviewed = finished = False
    errors = copy_count = 0

    def observe(event, message):
        nonlocal state
        history.append(f"[{event.name.lower()}] {message.rstrip()}")
        tokens = tokenize(message) if encode_event is None else encode_event(event, message)
        state = model.observe(state, torch.tensor([event]), torch.tensor([tokens]))

    observe(Event.TASK, task.instruction)
    for _ in range(13):
        kind, file, slot = (int(score.argmax(dim=-1).item()) for score in model.decisions(state))
        action = Action(kind)
        details = f" {FILES[file]}" if action in (Action.READ, Action.PATCH, Action.REPORT) else ""
        if action in (Action.PATCH, Action.REPORT):
            details += f" function #{slot + 1}"
        history.append(f">>> {action.name.lower()}{details}")
        if action == Action.FINISH:
            finished = True
            break
        if action == Action.READ:
            observe(Event.SOURCE, repo.read(file))
        elif action == Action.TEST:
            passed, report = repo.check(reviewed)
            observe(Event.TEST, report)
            if passed and not reviewed:
                if review is not None:
                    task = replace(task, switch=review(tuple(history)))
                    repo.task = task
                reviewed = True
                if reset:
                    state = model.initial_state(1)
                observe(Event.REVIEW, task.review)
        else:
            try:
                references = repo.references(file, slot)
                if action == Action.PATCH and apply_tree is not None:
                    text, copies = apply_tree(model, state, references, repo, file, slot)
                else:
                    text, copies = model.generate(state, int(action == Action.REPORT), references)
                copy_count += len(copies)
                history.append(text)
                if action == Action.PATCH:
                    if apply_tree is None:
                        repo.patch(file, slot, text)
                    generated.append(text)
                    observe(Event.PATCH, "Patch written.")
                else:
                    reports.append(text)
                    observe(Event.MESSAGE, "Message emitted.")
            except (ValueError, SyntaxError, cst.ParserSyntaxError):
                errors += 1
                event = Event.PATCH if action == Action.PATCH else Event.MESSAGE
                observe(event, "Output rejected.")

    passed, report = repo.check(reviewed, hidden=True)
    expected_report = f"Updated {task.layout[task.file][task.slot]} in {FILES[task.file]}."
    output_matches = reports == ([expected_report] if task.report else [])
    exact_style = repo.uses_named_result() == task.named_result
    preserves = repo.preserves_other_functions()
    return {
        "success": finished and reviewed and passed and preserves and exact_style and output_matches,
        "code_pass": passed and preserves and exact_style,
        "reached_review": reviewed, "finished": finished, "report_pass": output_matches,
        "errors": errors, "copy_count": copy_count,
        "named_locals": task.named_result and repo.uses_named_result(),
        "history": history, "patches": generated, "hidden_report": report,
        "diff": "".join(difflib.unified_diff(
            repo.originals[task.file].splitlines(keepends=True),
            repo.path(task.file).read_text(encoding="utf-8").splitlines(keepends=True),
            fromfile=f"a/{FILES[task.file]}", tofile=f"b/{FILES[task.file]}",
        )),
    }


def benchmark(model, count, split, start, reset=False, *, task_factory=generate, apply_tree=None, encode_event=None):
    tallies = {key: 0 for key in ("success", "code_pass", "reached_review", "finished",
                                 "report_pass", "errors", "copy_count", "named_locals")}
    groups = {key: {"total": 0, "success": 0} for key in ("switch", "keep", "named_local", "report_requested")}
    tick = time.perf_counter()
    for i in range(count):
        task = task_factory(start + i, split)
        with tempfile.TemporaryDirectory(prefix="recurrent-v2-") as directory:
            result = rollout(model, task, directory, reset=reset, apply_tree=apply_tree, encode_event=encode_event)
        for key in tallies:
            tallies[key] += result[key]
        active = ["switch" if task.switch else "keep"]
        if task.named_result:
            active.append("named_local")
        if task.report:
            active.append("report_requested")
        for key in active:
            groups[key]["total"] += 1
            groups[key]["success"] += result["success"]
    return {"split": split, "seed": start, "episodes": count, "reset_before_review": reset,
            **tallies, **groups, "seconds": round(time.perf_counter() - tick, 3)}


def train(args):
    torch.manual_seed(args.seed)
    model = Controller()
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    fields = dataset(args.examples, 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    best = (-1, -1, float("-inf"))
    for epoch in range(args.epochs):
        model.train()
        losses = []
        text_losses = []
        for batch in torch.randperm(args.examples).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss, text_loss = loss_for_batch(model, *(field[batch] for field in fields))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
            text_losses.append(text_loss.item())
        model.eval()
        validation = benchmark(model, 64, "validation_names", 100_000)
        mean_loss = sum(losses) / len(losses)
        rating = (validation["success"], validation["code_pass"], -mean_loss)
        if rating > best:
            best = rating
            torch.save({
                "model": model.state_dict(), "seed": args.seed, "training_examples": args.examples,
                "epochs_trained": epoch + 1, "validation": validation,
            }, args.checkpoint)
        print(f"epoch={epoch + 1} loss={mean_loss:.4f} text_loss={sum(text_losses)/len(text_losses):.4f} validation={rating[0]}/64", flush=True)


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = Controller()
    model.load_state_dict(checkpoint.pop("model"))
    return model.eval(), checkpoint


def evaluate(args):
    model, training = load(args.checkpoint)
    cases = [(split, False) for split in OBSERVED_SPLITS] + [("names", True)]
    results = []
    for split, reset in cases:
        row = benchmark(model, args.examples, split, TEST_SEED, reset=reset)
        results.append(row)
        print(json.dumps(row), flush=True)
    report = {"parameters": sum(p.numel() for p in model.parameters()), "training": training, "runs": results}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def demo(args, *, load_model=load, task_factory=generate, apply_tree=None, encode_event=None):
    model, _ = load_model(args.checkpoint)
    task = task_factory(args.task_seed, args.split)
    shown = 0

    def show(history):
        nonlocal shown
        print("\n".join(history[shown:]))
        shown = len(history)

    def ask_review(history):
        show(history)
        while True:
            choice = input("Keep the current mode or switch? [keep/switch] ").strip().lower()
            if choice in ("keep", "switch"):
                return choice == "switch"

    with tempfile.TemporaryDirectory(prefix="recurrent-v2-demo-") as directory:
        result = rollout(
            model, task, directory, review=ask_review if args.interactive else None,
            apply_tree=apply_tree, encode_event=encode_event,
        )
    show(result["history"])
    print(f"[hidden tests] {result['hidden_report']}")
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
            command.add_argument("--examples", type=int, default=4096)
            command.add_argument("--epochs", type=int, default=14)
            command.add_argument("--batch-size", type=int, default=96)
            command.add_argument("--seed", type=int, default=42)
        elif name == "evaluate":
            command.add_argument("--examples", type=int, default=256)
            command.add_argument("--output", default="results.json")
        else:
            command.add_argument("--task-seed", type=int, default=200_022)
            command.add_argument("--split", choices=OBSERVED_SPLITS, default="names")
            command.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raise SystemExit(args.run(args))


if __name__ == "__main__":
    main()
