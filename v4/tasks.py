"""List-processing contracts, curriculum splits and feedback trajectories."""

import ast
from dataclasses import dataclass
import random

from controller import MAX_TOKENS, tokenize
from fixtures import Event, FILES, MODES, Task, generate

from grammar import BY_VALUE, OUTER_SIZE, Node


AGGREGATES = ("count", "sum", "product")
FILTERS = ("all", "above", "below", "between", "until", "outside")
EXCLUDED = (3, 4, 5)
DIRECTIVES = ("Filter: {kind}.", "Use the {kind} filter.", "Apply the {kind} selection.")
VARIED_PROMPTS = (
    "Apply the {family} contract in {mode} mode to {symbol} in {file}. Add {offset} to the accumulator.",
    "Update {symbol} in {file}. Add {offset} to the final result. Use the {mode} {family} contract.",
    "Target {file}, function {symbol}. With mode {mode}, compute {family}. Add {offset} after iteration.",
    "The {family} operation belongs in {symbol} of {file}. Increase the result by {offset}. Mode: {mode}.",
)
FRESH_PROMPT = "In module {file}, make {symbol} use {mode} mode for its {family}. Increase the final value by {offset}."
PUBLIC = (((), 2), ((-1, 0, 1, 3, 4), 3), ((3, 1, 2), 3), ((2, 2, -2, 1), 2), ((-1, -3, 4), -2))
HIDDEN = (
    ((), -4), ((0, 0, 4, -2, 2), 2), ((3, 4, -3, 0, 1), 3), ((-2, -4, 2, 3, 7), 4),
    ((5, -2, 5, 7, 0), 5), ((1, -2, 0, 2, -1), 3), ((-3, 1, 4, -2, 0), -2),
    ((1, 2, 1, -1, 0, 3), 5), ((1, 3, 2, -1, 4), 0),
)
PREDICATES = {
    1: (Node.GT, Node.ITEM, Node.LIMIT),
    2: (Node.LT, Node.ITEM, Node.LIMIT),
    3: (Node.AND, Node.GT, Node.ITEM, Node.ZERO, Node.LT, Node.ITEM, Node.LIMIT),
    4: (Node.LT, Node.ITEM, Node.LIMIT),
    5: (Node.OR, Node.LT, Node.ITEM, Node.ZERO, Node.GT, Node.ITEM, Node.LIMIT),
}
UPDATES = (
    (Node.ZERO, Node.ADD_INTO, Node.ONE), (Node.ZERO, Node.ADD_INTO, Node.TWO),
    (Node.ZERO, Node.ADD_INTO, Node.ITEM), (Node.ZERO, Node.ADD_INTO, Node.PLUS, Node.ITEM, Node.ITEM),
    (Node.ONE, Node.MUL_INTO, Node.ITEM), (Node.ONE, Node.MUL_INTO, Node.PLUS, Node.ITEM, Node.ONE),
)


@dataclass(frozen=True)
class LoopTask(Task):
    filter_id: int
    filter_prompt: str
    long_seed: int | None = None

    @property
    def instruction(self):
        directive = self.filter_prompt.format(kind=FILTERS[self.filter_id])
        description = self.prompt.format(
            file=FILES[self.file], symbol=self.layout[self.file][self.slot],
            family=AGGREGATES[self.family], mode=MODES[self.mode], offset=self.offset,
        )
        report = "Report the change." if self.report else "Finish silently."
        return f"{directive}\n{description} Process the list. Use a named accumulator. {report} Leave other functions unchanged."

    def expected_value(self, sequence, limit, reviewed):
        alternate = bool(self.operator(reviewed) % 2)
        result = int(self.family == 2)
        for item in sequence:
            if self.filter_id == 4 and item >= limit:
                break
            if self.filter_id == 1 and item <= limit:
                continue
            if self.filter_id == 2 and item >= limit:
                continue
            if self.filter_id == 3 and not 0 < item < limit:
                continue
            if self.filter_id == 5 and not (item < 0 or item > limit):
                continue
            if self.family == 0:
                result += 2 if alternate else 1
            elif self.family == 1:
                result += item * (2 if alternate else 1)
            else:
                result *= item + alternate
        return result + self.offset

    def test_cases(self, hidden=False):
        cases = [(list(items), limit) for items, limit in (HIDDEN if hidden else PUBLIC)]
        if hidden and self.long_seed is not None:
            rng = random.Random(self.long_seed)
            for length in (18, 30, 48, 96) * 3:
                cases.append(([rng.randrange(-9, 10) for _ in range(length)], rng.randrange(-8, 10)))
        return cases

    def parameter_text(self, file, slot, a, b):
        if (file, slot) == (self.file, self.slot):
            return f"{a}: list[int], {b}: int"
        return super().parameter_text(file, slot, a, b)

    def is_named_body(self, body):
        return (
            len(body) == 3 and isinstance(body[0], ast.Assign)
            and isinstance(body[1], ast.For) and isinstance(body[2], ast.Return)
            and any(isinstance(node, ast.Name) and node.id == body[0].targets[0].id for node in ast.walk(body[2]))
        )


def make_task(seed, split="names"):
    base_split = {
        "easy": "augmented", "mixed": "augmented", "varied": "augmented",
        "composition": "names", "recovery": "names", "long": "names", "fresh_wording": "names",
    }.get(split, split)
    base = generate(seed, base_split)
    rnd = random.Random(seed + 47_031)
    if split == "composition":
        filter_id = EXCLUDED[base.family]
    else:
        size = 3 if split == "easy" else len(FILTERS)
        filter_id = rnd.choice([i for i in range(size) if i != EXCLUDED[base.family]])
    prompt = DIRECTIVES[2] if split == "paraphrase" else rnd.choice(DIRECTIVES[:2])
    description = base.prompt
    if split == "varied" and seed % 4:
        description = rnd.choice(VARIED_PROMPTS)
        prompt = rnd.choice((*DIRECTIVES[:2], "Select {kind} entries.", "Use selection {kind}."))
    if split == "fresh_wording":
        description = FRESH_PROMPT
        prompt = "Pick the {kind} entries."
    return LoopTask(
        **{**vars(base), "named_result": True, "prompt": description}, filter_id=filter_id, filter_prompt=prompt,
        long_seed=seed if split == "long" else None,
    )


def encode_tree(task, reviewed):
    body = (Node.UPDATE_HOLE,)
    if task.filter_id:
        predicate = PREDICATES[task.filter_id]
        if task.filter_id == 4:
            body = (Node.BRANCH, *predicate, *body, Node.BREAK)
        else:
            body = (Node.GUARD, *predicate, *body)
    result = (Node.RETURN_PLUS, BY_VALUE[task.offset]) if task.offset else (Node.RETURN,)
    outer = [Node.PROGRAM, Node.SEED_HOLE, Node.FOR, *body, *result]
    return outer + [Node.PAD] * (OUTER_SIZE - len(outer)) + [Node.REDUCER, *UPDATES[task.operator(reviewed)]]


def encode_event(event, message):
    if event == Event.TASK:
        directive, task = message.split("\n", 1)
        return tokenize(task) + tokenize(directive)
    return tokenize(message) + [0] * MAX_TOKENS


def recover_episode(rows):
    event, tokens, _, text, _ = rows[2]
    neutral = [-1] * 4
    no_output = [0] * len(text)
    initial_test = (event, tokens, (-1, -1, -1), no_output, neutral)
    # The environment applied a bad edit. The learner sees the acknowledgement and the failed tests.
    return [*rows[:2], initial_test, rows[3], *rows[2:]]
