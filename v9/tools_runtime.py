"""Learned action loop over a bounded synthetic Python repository."""

import ast
from enum import IntEnum
from pathlib import Path

import libcst as cst
import torch

from controller import LEFT, RIGHT
from fixtures import Event, FILES, Repository, functions, original_source
from grammar import MAX_BODY, MAX_RESULT, Node, build
from policy import encode_event


class Action(IntEnum):
    READ_FILE = 0
    RUN_TESTS = 1
    PATCH = 2
    FINISH = 3
    READ_TESTS = 4


BUILTINS = {"list": list, "int": int, "min": min, "max": max, "abs": abs, "len": len, "range": range}
HORIZON = 9
SUCCESS = "Tests passed. 2 of 2 cases passed."
FAILURE = "Tests failed. 0 of 2 cases passed."


class Workspace:
    def __init__(self, scenario, directory):
        self.scenario = scenario
        self.task = scenario.task
        self.repo = Repository(self.task, directory)
        self.test_path = Path(directory) / "test_contract.py"
        text = scenario.tests if scenario.access == "masked" else scenario.test_source
        self.test_path.write_text(text, encoding="utf-8")
        statements = ast.parse(self.test_path.read_text(encoding="utf-8")).body
        self.test_lines = tuple(
            compile(ast.Module(body=[node], type_ignores=[]), self.test_path.name, "exec")
            for node in statements
        )
        self.revision = 0
        self.tested_revision = -1
        self.last_pass = False

    def read_tests(self):
        if self.scenario.access != "masked":
            return self.test_path.read_text(encoding="utf-8")
        return self.scenario.test_source

    def globals(self):
        namespace = {"__builtins__": BUILTINS}
        target = self.repo.path(self.task.file)
        exec(compile(target.read_text(encoding="utf-8"), target.name, "exec"), namespace)
        return namespace

    def run_tests(self, *, record=True):
        namespace = self.globals()
        passed = 0
        for line in self.test_lines:
            try:
                exec(line, namespace)
            except AssertionError:
                continue
            passed += 1
        total = len(self.test_lines)
        success = passed == total
        if record:
            self.tested_revision = self.revision
            self.last_pass = success
        return f"Tests {'passed' if success else 'failed'}. {passed} of {total} cases passed."

    def patch(self, file, slot, body, result, *, corrupt=False):
        references = self.repo.references(file, slot)
        function = functions(cst.parse_module(self.repo.sources[file]))[slot]
        if any(parameter.annotation is None or cst.Module(()).code_for_node(parameter.annotation.annotation) != "list[int]"
               for parameter in function.params.params):
            raise ValueError("Both inputs must be integer lists")
        tree = build(body, result, references[LEFT], references[RIGHT])
        if corrupt:
            returned = tree.body[-1]
            returned.value = ast.BinOp(left=returned.value, op=ast.Add(), right=ast.Constant(1))
            ast.fix_missing_locations(tree)
        source = ast.unparse(tree)
        self.repo.replace_body(file, slot, cst.parse_module(source + "\n").body)
        self.revision += 1
        return source

    def hidden(self):
        target = self.task.layout[self.task.file][self.task.slot]
        function = self.globals()[target]
        passed = sum(function(a, b) == self.task.expected_value(a, b, False) for a, b in self.scenario.hidden)
        return passed == len(self.scenario.hidden), f"{passed} of {len(self.scenario.hidden)}"

    def restore_stub(self, file, slot):
        refs = self.repo.references(file, slot)
        source = f"return {refs[LEFT]}"
        self.repo.replace_body(file, slot, cst.parse_module(source + "\n").body)
        self.revision += 1
        return source


def episode(scenario, repair=False):
    task = scenario.task
    rows = []

    def step(event, message, action=-1, file=-1, slot=-1):
        tree = task.program.tree if action == Action.PATCH else ((), ())
        body, result = tree
        rows.append((
            int(event), encode_event(event, message), (int(action), file, slot),
            [*body, *((Node.PAD,) * (MAX_BODY - len(body)))],
            [*result, *((Node.PAD,) * (MAX_RESULT - len(result)))],
        ))

    step(Event.TASK, task.instruction, Action.READ_FILE, task.file)
    if scenario.should_read:
        step(Event.SOURCE, original_source(task, task.file), Action.READ_TESTS)
        step(Event.REVIEW, scenario.test_source, Action.PATCH, task.file, task.slot)
    else:
        step(Event.SOURCE, original_source(task, task.file), Action.PATCH, task.file, task.slot)
    step(Event.PATCH, "Patch written.", Action.RUN_TESTS)
    if repair:
        if scenario.should_read:
            step(Event.TEST, FAILURE, Action.PATCH, task.file, task.slot)
        else:
            step(Event.TEST, FAILURE, Action.READ_TESTS)
            step(Event.REVIEW, scenario.test_source, Action.PATCH, task.file, task.slot)
        step(Event.PATCH, "Patch written.", Action.RUN_TESTS)
    step(Event.TEST, SUCCESS, Action.FINISH)
    while len(rows) < HORIZON:
        step(Event.PATCH, "")
    return rows


@torch.inference_mode()
def rollout(model, scenario, directory, *, capture=False, inject_failure=False):
    workspace = Workspace(scenario, directory)
    state = model.initial_state(1)
    history = []
    calls = {name.lower(): 0 for name in Action.__members__}
    first_patch = first_patch_read = finished = False
    patched = False
    failure_seen = read_after_failure = False
    rejected = 0
    generator = torch.Generator()
    inject = inject_failure

    def observe(event, message):
        nonlocal state
        if capture:
            tag = "test_source" if event == Event.REVIEW else event.name.lower()
            history.append(f"[{tag}] {message.rstrip()}")
        state = model.observe(state, torch.tensor([event]), torch.tensor([encode_event(event, message)]))

    observe(Event.TASK, scenario.task.instruction)
    for _ in range(13):
        kind, file, slot = (int(scores.argmax(-1)) for scores in model.decisions(state))
        action = Action(kind)
        calls[action.name.lower()] += 1
        if capture:
            reference = f" {FILES[file]}" if action in (Action.READ_FILE, Action.PATCH) else ""
            location = f" function #{slot + 1}" if action == Action.PATCH else ""
            history.append(f">>> {action.name.lower()}{reference}{location}")
        if action == Action.FINISH:
            finished = True
            break
        if action == Action.READ_FILE:
            observe(Event.SOURCE, workspace.repo.read(file))
        elif action == Action.READ_TESTS:
            read_after_failure |= failure_seen
            observe(Event.REVIEW, workspace.read_tests())
        elif action == Action.RUN_TESTS:
            report = workspace.run_tests()
            failure_seen |= report.startswith("Tests failed.")
            observe(Event.TEST, report)
        elif action == Action.PATCH:
            try:
                body, result = model.program(state, 0, generator)
                source = workspace.patch(file, slot, body, result, corrupt=inject)
                if inject and workspace.run_tests(record=False) == SUCCESS:
                    source = workspace.restore_stub(file, slot)
                if capture:
                    if inject:
                        history.append("[injected] Added one to the return value.")
                    history.append(source)
                if not patched:
                    first_patch = workspace.hidden()[0]
                    first_patch_read = calls["read_tests"] > 0
                    patched = True
                inject = False
                observe(Event.PATCH, "Patch written.")
            except (ValueError, SyntaxError, cst.ParserSyntaxError):
                rejected += 1
                observe(Event.PATCH, "Output rejected.")

    hidden, checked = workspace.hidden()
    preserved = workspace.repo.preserves_other_functions()
    tested = workspace.tested_revision == workspace.revision and workspace.last_pass
    return {
        "success": hidden and preserved and finished and tested, "first_patch_correct": first_patch,
        "read_before_patch": first_patch_read, "finished": finished, "tested_final": tested,
        "read_after_failure": read_after_failure, "rejected": rejected, "calls": calls,
        "hidden_report": checked, "history": history,
    }
