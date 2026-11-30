"""Public Python assertions and matched tasks with different test contracts."""

from dataclasses import dataclass, replace
import random

from controller import MAX_TOKENS, WORDS
from fixtures import FILES
from programs import challenge, compile_program
from scan_data import FRESH, STRUCTURAL
from tasks import case_bank


ACCESS = ("masked", "code", "explained")
UNAVAILABLE = "# The public test source is unavailable."
CANDIDATE_INPUTS = (
    ([2], []), ([1, 3], []), ([-2, 1], []), ([2, -1, 3], []),
    ([], [2]), ([], [1, 3]), ([], [-2, 1]), ([], [2, -1, 3]),
    ([2, 3], [-2, 1]), ([-2, 1], [2, 3]), ([1, 2], [1, 2]), ([], []),
)
EXPLANATIONS = {
    "peak_before": "Check the maximum before updating the signed running total.",
    "reset_peak_before": "Negative values reset the total. Else check the maximum before adding.",
    "upward_distance": "Count positive rises by the amount above the previous element.",
    "current_above_updated": "Compare the element against the running total after adding it.",
    "drawdown": "Check the largest drop from an earlier running sum peak.",
    "nested_prefix_peak": "Start a new subtotal for each left value. Keep the largest across all inner prefixes.",
}
FOCUSED_CASES = {
    "peak_before": (([2, 3], []), ([3, -2, 4], [])),
    "reset_peak_before": (([2, 3, -1, 4, 0], []), ([2, -2, 1], [])),
    "upward_distance": (([2, -1, 3], []), ([-3, -1, 0], [])),
    "current_above_updated": (([-2, 1, 3], []), ([1, -3, 0], [])),
    "drawdown": (([5, -2, -4, 3], []), ([-2, 4, -1], [])),
    "nested_prefix_peak": (([3, 1], [1, 4, 0]), ([-1, 2], [0, -2])),
}


def output(spec, left, right):
    oracle = spec.oracle if spec.oracle else compile_program(spec.tree)
    return oracle(left, right)


def input_key(pair):
    return tuple(map(tuple, pair))


def usable_inputs(task, seed, pair=None):
    rng = random.Random(seed + 463_811)
    choices = list(CANDIDATE_INPUTS)
    rng.shuffle(choices)
    if pair:
        differs = [item for item in choices if output(pair[0], *item) != output(pair[1], *item)]
        if not differs:
            differs = [item for item in case_bank(seed + 8_100, 160)
                       if sum(map(len, item)) <= 6 and output(pair[0], *item) != output(pair[1], *item)]
        if not differs:
            raise ValueError(f"No short discriminating input for {pair[0].name}")
        first = differs[0]
    else:
        first = choices[0]
    companion = next(item for item in choices if input_key(item) != input_key(first))
    public = (first, companion)
    keys = {input_key(item) for item in public}
    hidden = tuple((a, b) for a, b in task.test_cases(hidden=True) if input_key((a, b)) not in keys)
    return public, hidden


@dataclass(frozen=True)
class Scenario:
    task: object
    public: tuple
    hidden: tuple
    explanation: str
    access: str
    should_read: bool = True

    @property
    def tests(self):
        target = self.task.layout[self.task.file][self.task.slot]
        assertions = [f"assert {target}({a!r}, {b!r}) == {expected}" for a, b, expected in self.public]
        code = "\n".join(assertions) + "\n"
        assert len(WORDS.findall(code)) <= MAX_TOKENS
        return code

    @property
    def test_source(self):
        if self.access == "masked":
            return UNAVAILABLE
        if self.access == "code":
            return self.tests
        comment = f"# {self.explanation}\n"
        source = comment + self.tests
        if len(WORDS.findall(source)) > MAX_TOKENS:
            matches = list(WORDS.finditer(comment))
            available = MAX_TOKENS - len(WORDS.findall(self.tests))
            comment = comment[:matches[available - 1].end()] + "\n" if available else ""
            source = comment + self.tests
        return source


def make_scenario(seed, spec, access, *, pair=None, split="names", should_read=True, focused=False, extra_hidden=0):
    if pair:
        goal = pair[0].goal.replace("before adding to A", "at the point specified by the public tests")
        goal = goal.replace("after adding to A", "at the point specified by the public tests")
        assert "before adding to A" not in goal and goal != pair[0].goal
        explanation = (
            "Check B before updating A at each iteration." if spec.name.endswith("/before")
            else "Check B after updating A at each iteration."
        )
        spec = replace(spec, goal=goal)
    else:
        explanation = EXPLANATIONS.get(spec.name, spec.goal)
    task = challenge(seed, spec, split)
    visible, hidden = usable_inputs(task, seed, pair)
    if focused:
        visible = FOCUSED_CASES[spec.name]
        visible_keys = {input_key(item) for item in visible}
        hidden = tuple(pair for pair in task.test_cases(hidden=True) if input_key(pair) not in visible_keys)
    if extra_hidden:
        seen = {input_key(item) for item in (*visible, *hidden)}
        rng = random.Random(seed + 473_920)
        additional = []
        while len(additional) < extra_hidden:
            candidate = tuple([rng.randrange(-7, 8) for _ in range(rng.randrange(12))] for _ in range(2))
            key = input_key(candidate)
            if key not in seen:
                seen.add(key)
                additional.append(candidate)
        hidden = (*hidden, *additional)
    public = tuple((a, b, task.expected_value(a, b, False)) for a, b in visible)
    if not should_read:
        task = replace(task, program=replace(spec, goal="Use this complete contract. " + spec.goal))
    return Scenario(task, public, hidden, explanation, access, should_read)


def pair_for_seed(pairs, seed):
    # All variants are selected by a seed independent of which order is evaluated.
    return pairs[random.Random(seed + 448_791).randrange(len(pairs))]


def heldout_programs():
    return (*FRESH, *STRUCTURAL)
