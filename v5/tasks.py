"""Parameterized tasks and audited algorithm-level holdouts."""

from dataclasses import dataclass
import ast
import random

from fixtures import FILES, Task, generate
from grammar import Node as N


def seq(*statements):
    return tuple(token for statement in statements for token in (N.SEQ, *statement)) + (N.END,)


def loop(side, *statements):
    return side, *seq(*statements)


def conditional(condition, yes, no=None):
    if no is None:
        return N.IF, *condition, *seq(yes)
    return N.IF_ELSE, *condition, *seq(yes), *seq(no)


def inc(variable, *expression):
    return N.INC, variable, *expression


def set_(variable, *expression):
    return N.SET, variable, *expression


@dataclass(frozen=True)
class Body:
    instructions: tuple[str, ...]
    nodes: tuple[N, ...]
    oracle: object


BODIES = {
    "sums": Body(
        ("Store the sums of the left list in A and the right list in B.",
         "Total each list separately. Put the left total in A and the right total in B."),
        seq(loop(N.EACH_LEFT, inc(N.A, N.READ_I)), loop(N.EACH_RIGHT, inc(N.B, N.READ_I))),
        lambda a, b: (sum(a), sum(b), 0),
    ),
    "absolute_sums": Body(
        ("Add absolute left values to A and absolute right values to B.",
         "For both lists, sum magnitudes. Store the left result in A and right in B."),
        seq(loop(N.EACH_LEFT, inc(N.A, N.ABS, N.READ_I)), loop(N.EACH_RIGHT, inc(N.B, N.ABS, N.READ_I))),
        lambda a, b: (sum(map(abs, a)), sum(map(abs, b)), 0),
    ),
    "signs": Body(
        ("Count positive left values in A and nonpositive left values in B.",
         "Split the left list by sign. Record positives in A and everything else in B."),
        seq(loop(N.EACH_LEFT, conditional((N.GT, N.READ_I, N.ZERO), inc(N.A, N.ONE), inc(N.B, N.ONE)))),
        lambda a, b: (sum(x > 0 for x in a), sum(x <= 0 for x in a), 0),
    ),
    "pair_equal": Body(
        ("For cross-list pairs, count equal values in A and all pairs in B.",
         "Put the number of matching left-right pairs in A. Count every pair in B."),
        seq(loop(N.EACH_LEFT, loop(N.EACH_RIGHT,
            conditional((N.EQ, N.READ_I, N.READ_J), inc(N.A, N.ONE)), inc(N.B, N.ONE)))),
        lambda a, b: (sum(x == y for x in a for y in b), len(a) * len(b), 0),
    ),
    "pair_less": Body(
        ("Count cross-list pairs with left greater than right in A. Count every pair in B.",
         "Put left-right pairs with the smaller value on the right in A and all pairs in B."),
        seq(loop(N.EACH_LEFT, loop(N.EACH_RIGHT,
            conditional((N.GT, N.READ_I, N.READ_J), inc(N.A, N.ONE)), inc(N.B, N.ONE)))),
        lambda a, b: (sum(x > y for x in a for y in b), len(a) * len(b), 0),
    ),
    "last_and_total": Body(
        ("For each left value, add it to A and set B to the current value.",
         "Store the left sum in A and the last left value in B, or zero when absent."),
        seq(loop(N.EACH_LEFT, inc(N.A, N.READ_I), set_(N.B, N.READ_I))),
        lambda a, b: (sum(a), a[-1] if a else 0, 0),
    ),
    "indices": Body(
        ("Sum the indices of positive left values into A and count them in B.",
         "For positive left entries, add the index to A and increment B."),
        seq(loop(N.EACH_LEFT, (N.IF, N.GT, N.READ_I, N.ZERO, *seq(inc(N.A, N.INDEX_I), inc(N.B, N.ONE))))),
        lambda a, b: (sum(i for i, x in enumerate(a) if x > 0), sum(x > 0 for x in a), 0),
    ),
    "ranges": Body(
        ("Count positive left values below two in A. Count zero or negative right values in B.",
         "Set A to the count of left entries strictly between zero and two. Count nonpositive right entries in B."),
        seq(loop(N.EACH_LEFT, conditional((N.AND, N.GT, N.READ_I, N.ZERO, N.LT, N.READ_I, N.TWO), inc(N.A, N.ONE))),
            loop(N.EACH_RIGHT, conditional((N.OR, N.EQ, N.READ_I, N.ZERO, N.LT, N.READ_I, N.ZERO), inc(N.B, N.ONE)))),
        lambda a, b: (sum(0 < x < 2 for x in a), sum(x <= 0 for x in b), 0),
    ),
    "difference_from_two": Body(
        ("Sum absolute distances from two on the left into A. Keep the left length in B.",
         "For left values add their distance to two to A, and count the values in B."),
        seq(loop(N.EACH_LEFT, inc(N.A, N.ABS, N.MINUS, N.READ_I, N.TWO), inc(N.B, N.ONE))),
        lambda a, b: (sum(abs(x - 2) for x in a), len(a), 0),
    ),
    "three_slots": Body(
        ("Sum the left in A, count right entries in B, and count positive right entries in C.",
         "Compute the left total A, the right count B and the number of positive right entries C."),
        seq(loop(N.EACH_LEFT, inc(N.A, N.READ_I)), loop(N.EACH_RIGHT,
            inc(N.B, N.ONE), conditional((N.GT, N.READ_I, N.ZERO), inc(N.C, N.ONE)))),
        lambda a, b: (sum(a), len(b), sum(y > 0 for y in b)),
    ),
    "three_visits": Body(
        ("For each left value and each pair of right values, count visits in B and visits with a negative second right value in A.",
         "Traverse left, right, then right again. Count all visits in B and those with a negative innermost value in A."),
        seq(loop(N.EACH_LEFT, loop(N.EACH_RIGHT, loop(N.EACH_RIGHT, inc(N.B, N.ONE),
            conditional((N.LT, N.READ_K, N.ZERO), inc(N.A, N.ONE)))))),
        lambda a, b: (len(a) * len(b) * sum(y < 0 for y in b), len(a) * len(b) ** 2, 0),
    ),
    "compat_once": Body(
        ("Use the compatibility count from the reference test. Count left entries into A.",),
        seq(loop(N.EACH_LEFT, inc(N.A, N.ONE))),
        lambda a, b: (len(a), 0, 0),
    ),
    "compat_twice": Body(
        ("Use the compatibility count from the reference test. Count left entries into A.",),
        seq(loop(N.EACH_LEFT, inc(N.A, N.TWO))),
        lambda a, b: (2 * len(a), 0, 0),
    ),
}
NEW_BODIES = {
    "pair_balance": Body(
        ("For cross-list pairs, count equal pairs in A and unequal pairs in B.",),
        seq(loop(N.EACH_LEFT, loop(N.EACH_RIGHT,
            conditional((N.EQ, N.READ_I, N.READ_J), inc(N.A, N.ONE), inc(N.B, N.ONE))))),
        lambda a, b: (sum(x == y for x in a for y in b), sum(x != y for x in a for y in b), 0),
    ),
    "jumps": Body(
        ("Add absolute jumps between consecutive left values to A, starting from zero. Keep the previous value in B.",),
        seq(loop(N.EACH_LEFT, inc(N.A, N.ABS, N.MINUS, N.READ_I, N.B), set_(N.B, N.READ_I))),
        lambda a, b: (sum(abs(x - y) for x, y in zip(a, [0, *a])), a[-1] if a else 0, 0),
    ),
    "guarded_pairs": Body(
        ("For each positive left value, count strictly smaller right values into A.",),
        seq(loop(N.EACH_LEFT, conditional((N.GT, N.READ_I, N.ZERO),
            loop(N.EACH_RIGHT, conditional((N.GT, N.READ_I, N.READ_J), inc(N.A, N.ONE)))))),
        lambda a, b: (sum(x > y for x in a if x > 0 for y in b), 0, 0),
    ),
    "triples": Body(
        ("For each left value and each pair of right values, count triples whose two right values both equal the left value.",),
        seq(loop(N.EACH_LEFT, loop(N.EACH_RIGHT, loop(N.EACH_RIGHT,
            conditional((N.AND, N.EQ, N.READ_I, N.READ_J, N.EQ, N.READ_I, N.READ_K), inc(N.A, N.ONE)))))),
        lambda a, b: (sum(x == y == z for x in a for y in b for z in b), 0, 0),
    ),
}
RESULTS = {
    "first": ("Return A.", (N.A,), lambda a, b, c: a),
    "plus": ("Return the sum of A and B.", (N.PLUS, N.A, N.B), lambda a, b, c: a + b),
    "minus": ("Return A minus B.", (N.MINUS, N.A, N.B), lambda a, b, c: a - b),
    "distance": ("Return the absolute difference between A and B.", (N.ABS, N.MINUS, N.A, N.B), lambda a, b, c: abs(a - b)),
    "min": ("Return the smaller of A and B.", (N.MIN, N.A, N.B), min),
    "max": ("Return the larger of A and B.", (N.MAX, N.A, N.B), max),
    "three": ("Return A plus the difference between B and C.", (N.PLUS, N.A, N.MINUS, N.B, N.C), lambda a, b, c: a + b - c),
}
COMBINATIONS = (("sums", "distance"), ("signs", "max"), ("pair_equal", "distance"), ("three_slots", "three"))
WITHHELD = (("pair_balance", "distance"), ("jumps", "first"), ("guarded_pairs", "first"), ("triples", "first"))
BODIES_ALL = BODIES | NEW_BODIES
TRAIN = tuple((body, result) for body in BODIES if not body.startswith("compat")
              for result in RESULTS if (body, result) not in COMBINATIONS)
TRAIN += (("compat_once", "first"), ("compat_twice", "first"))


def oracle(body, result, left, right):
    a, b, c = BODIES_ALL[body].oracle(left, right)
    operation = RESULTS[result][2]
    return operation(a, b) if result in ("min", "max") else operation(a, b, c)


def case_bank(seed, count):
    rng = random.Random(seed)
    return [([rng.randrange(-3, 5) for _ in range(rng.randrange(7))],
             [rng.randrange(-3, 5) for _ in range(rng.randrange(7))]) for _ in range(count)]


@dataclass(frozen=True)
class ProgramTask(Task):
    body: str
    result: str
    wording: int
    seed: int
    probe_size: int | None = None

    @property
    def instruction(self):
        wording = BODIES_ALL[self.body].instructions
        routing = f"Repair {self.layout[self.file][self.slot]} in {FILES[self.file]}. Preserve the other functions."
        return f"{routing} {wording[self.wording % len(wording)]}\n{RESULTS[self.result][0]}"

    def expected_value(self, a, b, reviewed):
        return oracle(self.body, self.result, a, b)

    def test_cases(self, hidden=False):
        if hidden:
            return [([], []), ([2, -1, 0], [1, 0, 2]), *case_bank(self.seed + 500_000, 18)]
        rng = random.Random(self.seed + 1_000_000)
        size = rng.randint(1, 3) if self.probe_size is None else self.probe_size
        probe = ([rng.randrange(-2, 4) for _ in range(size)], [])
        return [probe, ([2, -1, 1], [1, 2]), ([-2, 0], []), ([], [3, -1]), *case_bank(self.seed, 2)]

    def parameter_text(self, file, slot, a, b):
        if (file, slot) == (self.file, self.slot):
            return f"{a}: list[int], {b}: list[int]"
        return super().parameter_text(file, slot, a, b)


def make_task(seed, split="seen", *, variant=None, scenario=None, probe_size=None):
    base = generate(seed, "augmented" if split.startswith("train") else
                    "validation_names" if split == "validation" else "names")
    rng = random.Random(seed + 83_003)
    if scenario is not None:
        body, result = scenario
    elif split == "diagnostic" or (split.startswith("train") and seed % 7 == 0):
        mode = rng.randrange(2) if variant is None else variant
        body, result = f"compat_{('once', 'twice')[mode]}", "first"
    else:
        pairs = {"composition": COMBINATIONS, "algorithm": WITHHELD}.get(split, TRAIN[:-2])
        if split == "train_easy":
            pairs = tuple(pair for pair in pairs if pair[0] not in
                          ("pair_equal", "pair_less", "ranges", "three_slots", "three_visits"))
        body, result = rng.choice(pairs)
    return ProgramTask(**vars(base), body=body, result=result, wording=rng.randrange(2), seed=seed, probe_size=probe_size)


def split_audit():
    tokens = lambda pair: (BODIES_ALL[pair[0]].nodes, RESULTS[pair[1]][1])
    train_trees = {tokens(pair) for pair in TRAIN}
    primitives = {node for pair in TRAIN for fragment in tokens(pair) for node in fragment}
    bank = case_bank(772_301, 160)
    signatures = {tuple(oracle(*pair, a, b) for a, b in bank) for pair in TRAIN}
    withheld = {}
    for pair in (*COMBINATIONS, *WITHHELD):
        tree = tokens(pair)
        missing = {node.name for fragment in tree for node in fragment if node not in primitives}
        signature = tuple(oracle(*pair, a, b) for a, b in bank)
        assert tree not in train_trees and signature not in signatures and not missing, (pair, sorted(missing))
        withheld["/".join(pair)] = {"exact_ast_in_training": False, "matching_training_output_vector": False,
                                    "unseen_productions": sorted(missing)}
    return {"training_programs": len(train_trees), "oracle_cases": len(bank), "withheld": withheld}
