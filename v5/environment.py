"""Fixture interaction and concrete public test feedback."""

import ast
import difflib

import libcst as cst
import torch

from controller import LEFT, RIGHT
from fixtures import Action, Event, FILES, Repository, functions, original_source
from grammar import MAX_BODY, MAX_RESULT, Node, build
from policy import encode_event
from tasks import BODIES_ALL, RESULTS


PASS = "Tests passed. 6 of 6 cases passed."
FAIL = "Tests failed. 0 of 6 cases passed."
HORIZON = 9


def counterexample(task, *, corrupted=False):
    a, b = task.test_cases()[0]
    expected = task.expected_value(a, b, False)
    actual = expected + 1 if corrupted else a
    return f"{FAIL} Input left={a!r}, right={b!r}. Expected {expected!r}. Actual {actual!r}."


def episode(task, recovery=False, masked=False):
    rows = []

    def step(event, message, action=-1, file=-1, slot=-1):
        if action == Action.PATCH:
            body, result = BODIES_ALL[task.body].nodes, RESULTS[task.result][1]
        else:
            body, result = (), ()
        rows.append((
            int(event), encode_event(event, message), (int(action), file, slot),
            list(body) + [Node.PAD] * (MAX_BODY - len(body)),
            list(result) + [Node.PAD] * (MAX_RESULT - len(result)),
        ))

    step(Event.TASK, task.instruction, Action.READ, task.file)
    step(Event.SOURCE, original_source(task, task.file), Action.TEST)
    step(Event.TEST, FAIL if masked else counterexample(task), Action.PATCH, task.file, task.slot)
    step(Event.PATCH, "Patch written.", Action.TEST)
    if recovery:
        step(Event.TEST, FAIL if masked else counterexample(task, corrupted=True), Action.PATCH, task.file, task.slot)
        step(Event.PATCH, "Patch written.", Action.TEST)
    step(Event.TEST, PASS, Action.FINISH)
    while len(rows) < HORIZON:
        step(Event.PATCH, "")
    return rows


@torch.inference_mode()
def rollout(model, task, directory, *, feedback=True, corrupt=False):
    repo = Repository(task, directory)
    state = model.initial_state(1)
    history = []
    patches = []
    actions = 0
    failed_tests = 0
    first_patch_pass = False
    finished = False
    injected = False
    rejected = 0

    def observe(event, message):
        nonlocal state
        history.append(f"[{event.name.lower()}] {message.rstrip()}")
        state = model.observe(state, torch.tensor([event]), torch.tensor([encode_event(event, message)]))

    observe(Event.TASK, task.instruction)
    for _ in range(13):
        kind, file, slot = (int(scores.argmax(-1)) for scores in model.decisions(state))
        action = Action(kind)
        details = f" {FILES[file]}" if action in (Action.READ, Action.PATCH) else ""
        if action == Action.PATCH:
            details += f" function #{slot + 1}"
        history.append(f">>> {action.name.lower()}{details}")
        if action == Action.FINISH:
            finished = True
            break
        actions += 1
        if action == Action.READ:
            observe(Event.SOURCE, repo.read(file))
        elif action == Action.TEST:
            passed, report = repo.check(False, diagnostics=feedback)
            failed_tests += not passed
            observe(Event.TEST, report)
        elif action == Action.PATCH:
            try:
                references = repo.references(file, slot)
                function = functions(cst.parse_module(repo.sources[file]))[slot]
                params = function.params.params
                module = cst.Module(())
                if any(p.annotation is None or module.code_for_node(p.annotation.annotation) != "list[int]" for p in params):
                    raise ValueError("Both inputs must be integer lists")
                body, result = model.generate_program(state)
                tree = build(body, result, references[LEFT], references[RIGHT])
                history.append("[ast] " + " ".join(node.name for node in body) + " | " + " ".join(node.name for node in result))
                inject = corrupt and not injected
                if inject:
                    injected = True
                    ret = tree.body[-1]
                    ret.value = ast.BinOp(left=ret.value, op=ast.Add(), right=ast.Constant(1))
                    ast.fix_missing_locations(tree)
                    history.append("[injected] Added one to the first generated return value.")
                text = ast.unparse(tree)
                repo.replace_body(file, slot, cst.parse_module(text + "\n").body)
                if inject and repo.check(False)[0]:
                    text = f"return {references[LEFT]}"
                    repo.replace_body(file, slot, cst.parse_module(text + "\n").body)
                    history.append("[injected] Restored the faulty stub for a guaranteed failure.")
                history.append(text)
                if not patches:
                    first_patch_pass = repo.check(False, hidden=True)[0]
                patches.append(text)
                observe(Event.PATCH, "Patch written.")
            except (ValueError, SyntaxError, cst.ParserSyntaxError):
                rejected += 1
                observe(Event.PATCH, "Output rejected.")
        else:
            observe(Event.MESSAGE, "Only editing and testing are available in this experiment.")

    hidden, report = repo.check(False, hidden=True)
    preserved = repo.preserves_other_functions()
    return {
        "success": finished and hidden and preserved, "code_pass": hidden and preserved,
        "first_patch_pass": first_patch_pass, "patch_count": len(patches),
        "rejected": rejected, "failed_tests": failed_tests, "actions": actions,
        "injected": injected, "history": history, "report": report,
        "diff": "".join(difflib.unified_diff(
            repo.originals[task.file].splitlines(keepends=True),
            repo.path(task.file).read_text(encoding="utf-8").splitlines(keepends=True),
            fromfile=f"a/{FILES[task.file]}", tofile=f"b/{FILES[task.file]}",
        )),
    }
