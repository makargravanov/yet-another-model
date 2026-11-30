"""Fixed fixture protocol and public test budgets for comparing candidate policies."""

from dataclasses import dataclass
import ast

import libcst as cst
import torch

from fixtures import Event, Repository, original_source
from grammar import build
from policy import encode_event
from programs import compile_program


@dataclass(frozen=True)
class Check:
    passed: int
    total: int
    message: str


class Fixture:
    def __init__(self, task):
        self.task = task
        self.public = [(a, b, task.expected_value(a, b, False)) for a, b in task.test_cases()]
        self.hidden = [(a, b, task.expected_value(a, b, False)) for a, b in task.test_cases(hidden=True)]

    @staticmethod
    def check_cases(function, inputs):
        passed = 0
        first = None
        for a, b, expected in inputs:
            actual = function(a, b)
            if actual == expected:
                passed += 1
            elif first is None:
                first = f" Input left={a!r}, right={b!r}. Expected {expected!r}. Actual {actual!r}."
        count = len(inputs)
        message = f"Tests {'passed' if passed == count else 'failed'}. {passed} of {count} cases passed."
        return Check(passed, count, message + (first or ""))

    def initial_check(self):
        return self.check_cases(lambda a, b: a, self.public)

    def test(self, program, *, hidden=False):
        return self.check_cases(compile_program(program), self.hidden if hidden else self.public)

    def events(self):
        return (
            (Event.TASK, self.task.instruction), (Event.SOURCE, original_source(self.task, self.task.file)),
            (Event.TEST, self.initial_check().message),
        )


def observe(model, state, event, message):
    return model.observe(state, torch.tensor([event]), torch.tensor([encode_event(event, message)]))


def repair_events(current, check):
    body, result = current
    text = "Current AST " + " ".join(token.name for token in body) + " Return " + " ".join(token.name for token in result)
    return ((Event.PATCH, text), (Event.TEST, check.message))


def initial_state(model, fixture):
    state = model.initial_state(1)
    for event, message in fixture.events():
        state = observe(model, state, event, message)
    return state


@torch.inference_mode()
def search(model, fixture, strategy, budget, seed, *, starting=None):
    generator = torch.Generator().manual_seed(seed)
    state = initial_state(model, fixture)
    candidate = model.program(state, 0, generator) if starting is None else starting
    start_check = fixture.test(candidate)
    current, check = candidate, start_check
    history = [(candidate, check.message, None)]
    tested = {candidate}
    while len(history) < budget and check.passed < check.total:
        repair = state
        for event, message in repair_events(current, check):
            repair = observe(model, repair, event, message)
        for attempt in range(10):
            temperature = 0.55 + attempt * 0.12
            if strategy == "local":
                proposal, site = model.local_edit(repair, current, temperature, generator)
            else:
                proposal, site = model.program(repair, temperature, generator), None
            if proposal not in tested:
                break
        else:
            break
        result = fixture.test(proposal)
        history.append((proposal, result.message, site.start if site else None))
        tested.add(proposal)
        if result.passed >= check.passed:
            current, check, state = proposal, result, repair
    hidden = fixture.test(current, hidden=True)
    return current, history, hidden.passed == hidden.total


@torch.inference_mode()
def oracle_at_k(model, fixture, limit, seed):
    generator = torch.Generator().manual_seed(seed)
    state = initial_state(model, fixture)
    distinct = set()
    first = found = False
    for index in range(limit):
        temperature = 0 if index == 0 else (0.65 if index % 2 else 1.05)
        candidate = model.program(state, temperature, generator)
        if candidate in distinct:
            continue
        distinct.add(candidate)
        check = fixture.test(candidate, hidden=True)
        passed = check.passed == check.total
        first |= passed and index == 0
        found |= passed
    return first, found, len(distinct)


def materialize(fixture, program, directory):
    task = fixture.task
    repo = Repository(task, directory)
    repo.read(task.file)
    tree = build(*program, *task.parameters[task.file][task.slot])
    text = ast.unparse(tree)
    repo.replace_body(task.file, task.slot, cst.parse_module(text + "\n").body)
    _, report = repo.check(False, hidden=True)
    return text, report, repo.preserves_other_functions()
