"""Rank executable hypotheses and ask bounded, discriminating questions."""

from collections import Counter
import math
import random

import torch

from bench import initial_state
from grammar import Node
from programs import compile_program


def key(a, b):
    return tuple(a), tuple(b)


def question_bank(seed, count=48):
    rng = random.Random(seed)
    # This bank uses only an input shape and a seed. Its construction never invokes a contract.
    inputs = dict.fromkeys((
        ((1,), ()), ((2, 1), ()), ((-1, 2), ()), ((2, -3, 4), ()),
        ((1, 2, 1), (-1, 0, 3)), ((3, 0, -2, 3), (2, -1, 0)),
    ))
    while len(inputs) < count:
        inputs[(
            tuple(rng.randrange(-4, 6) for _ in range(rng.randrange(1, 6))),
            tuple(rng.randrange(-4, 6) for _ in range(rng.randrange(0, 6))),
        )] = None
    return tuple(inputs)


def questions_for(fixture, seed):
    excluded = {key(a, b) for a, b, _ in (*fixture.public, *fixture.hidden)}
    return tuple(question for question in question_bank(78_019 ^ (seed % 4)) if question not in excluded)


def public_filter(trees, tests):
    functions = [(tree, compile_program(tree)) for tree in trees]
    for left, right, expected in tests:
        functions = [(tree, function) for tree, function in functions if function(left, right) == expected]
        if not functions:
            break
    return functions


@torch.inference_mode()
def neural_proposals(model, fixture, seed, count):
    generator = torch.Generator().manual_seed(seed)
    state = initial_state(model, fixture)
    trees = {}
    for index in range(count):
        temperature = 0 if index == 0 else (0.65 if index % 2 else 1.05)
        trees[model.program(state, temperature, generator)] = None
    return tuple(trees)


def mean_score(model, context, chunks):
    length = max(map(len, chunks))
    labels = torch.tensor([(*tokens, *((Node.PAD,) * (length - len(tokens)))) for tokens in chunks])
    logits = model.teacher(context.expand(labels.shape[0], -1), labels)
    values = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    valid = labels.ne(Node.PAD)
    return ((values * valid).sum(-1) / valid.sum(-1)).tolist()


@torch.inference_mode()
def prior_ranking(model, fixture, compatible):
    if not compatible:
        return []
    body_context, result_context = model.contexts(initial_state(model, fixture))
    ranked = []
    for start in range(0, len(compatible), 128):
        chunk = compatible[start:start + 128]
        body = mean_score(model, body_context, [entry[0][0] for entry in chunk])
        result = mean_score(model, result_context, [entry[0][1] for entry in chunk])
        ranked.extend((score_body + 0.5 * score_result, tree, function)
                      for (tree, function), score_body, score_result in zip(chunk, body, result, strict=True))
    return sorted(ranked, key=lambda row: -row[0])


def behavior_classes(ranked, questions):
    # Ranking is computed once; the highest-prior representative is kept for each identical signature.
    groups = {}
    for _, tree, function in ranked:
        signature = tuple(function(left, right) for left, right in questions)
        groups.setdefault(signature, tree)
    return groups


def entropy(values):
    counts = Counter(values)
    size = len(values)
    return -sum((count / size) * math.log2(count / size) for count in counts.values())


class ExampleTool:
    def __init__(self, answer, allowed, budget):
        self.answer = answer
        self.allowed = frozenset(allowed)
        self.budget = budget
        self.log = []

    def ask(self, question):
        if question not in self.allowed or any(row["question"] == question for row in self.log):
            raise ValueError("Question is unavailable")
        if len(self.log) >= self.budget:
            raise ValueError("Example budget exhausted")
        expected = self.answer(*question)
        if type(expected) is not int:
            raise ValueError("The contract expects an integer output")
        self.log.append({"question": question, "expected": expected})
        return expected


def select(groups, questions, tool, strategy, seed):
    survivors = list(groups)
    fixed = list(range(len(questions)))
    random.Random(seed).shuffle(fixed)
    asked = set()
    for _ in range(tool.budget if strategy != "passive" else 0):
        if len(survivors) < 2:
            break
        if strategy == "active":
            options = [(entropy([signature[index] for signature in survivors]), index)
                       for index in range(len(questions)) if index not in asked]
            if not options:
                break
            gain, index = max(options, key=lambda option: (option[0], -option[1]))
            if gain == 0:
                break
        else:
            index = fixed.pop() if fixed else None
            if index is None:
                break
        asked.add(index)
        question = questions[index]
        possible = sorted({signature[index] for signature in survivors})
        old_count = len(survivors)
        expected = tool.ask(question)
        survivors = [signature for signature in survivors if signature[index] == expected]
        tool.log[-1].update({"predictions": possible, "before": old_count, "after": len(survivors)})
    return groups[survivors[0]] if survivors else None
