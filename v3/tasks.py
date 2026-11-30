"""Arithmetic trees with wrappers, late revisions, and held-out compositions."""

from dataclasses import dataclass
import random

from controller import MAX_TOKENS, tokenize
from fixtures import Event, NUMERIC, Task, generate

from grammar import BY_VALUE, OUTER_NODES, Node


SHAPES = ("direct", "scaled", "clipped", "guarded")
PROMPTS = (
    "Result shape: {shape}.",
    "Use the {shape} shape.",
    "Make the result {shape}.",
)
# Every family and every wrapper appears in training. Each family omits one wrapper.
HELDOUT_SHAPES = (1, 2, 3)
OPERATIONS = (
    (Node.SUB, Node.LEFT, Node.RIGHT), (Node.SUB, Node.RIGHT, Node.LEFT),
    (Node.MIN, Node.LEFT, Node.RIGHT), (Node.MAX, Node.LEFT, Node.RIGHT),
    (Node.ADD, Node.LEFT, Node.RIGHT), (Node.MUL, Node.LEFT, Node.RIGHT),
)


@dataclass(frozen=True)
class TreeTask(Task):
    shape: int
    shape_prompt: str

    @property
    def instruction(self):
        return f"{self.shape_prompt.format(shape=SHAPES[self.shape])}\n{super().instruction}"

    def expected_value(self, a, b, reviewed):
        result = NUMERIC[self.operator(reviewed)](a, b)
        if self.shape == 1:
            result = 2 * result
        elif self.shape == 2:
            result = max(result, 0)
        elif self.shape == 3:
            result = result if a < b else 0
        return result + self.offset


def make_task(seed, split="familiar"):
    base = generate(seed, "names" if split == "composition" else split)
    rng = random.Random(seed + 47_031)
    excluded = HELDOUT_SHAPES[base.family]
    shape = excluded if split == "composition" else rng.choice([n for n in range(len(SHAPES)) if n != excluded])
    prompt = PROMPTS[2] if split in ("heldout", "paraphrase") else rng.choice(PROMPTS[:2])
    return TreeTask(**vars(base), shape=shape, shape_prompt=prompt)


def encode_tree(task, reviewed):
    base = (Node.HOLE,)
    if task.shape == 1:
        base = (Node.MUL, Node.TWO, *base)
    elif task.shape == 2:
        base = (Node.MAX, *base, Node.ZERO)
    elif task.shape == 3:
        base = (Node.IF_LT, Node.LEFT, Node.RIGHT, *base, Node.ZERO)
    if task.offset:
        base = (Node.ADD, *base, BY_VALUE[task.offset])
    outer = [Node.BIND_RETURN if task.named_result else Node.RETURN, *base]
    return outer + [Node.PAD] * (OUTER_NODES - len(outer)) + list(OPERATIONS[task.operator(reviewed)])


def encode_event(event, message):
    if event == Event.TASK:
        shape_line, instruction = message.split("\n", 1)
        return tokenize(instruction) + tokenize(shape_line)
    return tokenize(message) + [0] * MAX_TOKENS
