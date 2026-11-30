"""New training trees and independently specified held-out algorithms."""

import ast
from dataclasses import dataclass
from functools import cache
from itertools import accumulate, groupby, product

from grammar import Node as N, build
from tasks import BODIES_ALL, RESULTS, TRAIN, WITHHELD, ProgramTask, case_bank, conditional, inc, loop, make_task, seq, set_
from fixtures import FILES, generate


@dataclass(frozen=True)
class Program:
    name: str
    goal: str
    returns: str
    body: tuple
    result: tuple
    oracle: object = None

    @property
    def tree(self):
        return self.body, self.result


def existing(pair):
    body, result = pair
    spec = BODIES_ALL[body]
    return Program("/".join(pair), spec.instructions[0], RESULTS[result][0], spec.nodes, RESULTS[result][1])


OPERATIONS = {
    "sum": ("sum the values", (N.READ_I,), None),
    "magnitudes": ("sum the absolute values", (N.ABS, N.READ_I), None),
    "count": ("count the entries", (N.ONE,), None),
    "positives": ("count only positive entries", (N.ONE,), (N.GT, N.READ_I, N.ZERO)),
    "negatives": ("count only negative entries", (N.ONE,), (N.LT, N.READ_I, N.ZERO)),
    "indices": ("sum the indices of positive entries", (N.INDEX_I,), (N.GT, N.READ_I, N.ZERO)),
    "distance": ("sum the absolute distances from two", (N.ABS, N.MINUS, N.READ_I, N.TWO), None),
    "last": ("save the last value or zero", (N.READ_I,), None),
}


def statistic(side, op, variable):
    _, expression, guard = OPERATIONS[op]
    stmt = set_(variable, *expression) if op == "last" else inc(variable, *expression)
    if guard:
        stmt = conditional(guard, stmt)
    return loop(side, stmt)


def combinations():
    for left, right, result in product(OPERATIONS, OPERATIONS, ("first", "plus", "minus", "distance", "min", "max")):
        words = f"For the left list, {OPERATIONS[left][0]} into A. For the right list, {OPERATIONS[right][0]} into B."
        body = seq(statistic(N.EACH_LEFT, left, N.A), statistic(N.EACH_RIGHT, right, N.B))
        yield Program(f"statistics/{left}/{right}/{result}", words, RESULTS[result][0], body, RESULTS[result][1])
    for side, v in ((N.EACH_LEFT, "left"), (N.EACH_RIGHT, "right")):
        for sign, cmp in (("positive", N.GT), ("negative", N.LT)):
            for how, amount in (("their values", (N.READ_J,)), ("one", (N.ONE,)), ("their magnitudes", (N.ABS, N.READ_J))):
                nested = loop(N.EACH_RIGHT, conditional((cmp, N.READ_J, N.ZERO), inc(N.A, *amount)))
                body = seq(loop(side, nested, inc(N.B, N.ONE)))
                for result in ("first", "plus", "minus"):
                    words = f"For each {v} entry, add {how} for {sign} right entries into A. Count outer visits in B."
                    yield Program(f"nested/{v}/{sign}/{how}/{result}", words, RESULTS[result][0], body, RESULTS[result][1])
    for side, seq_name in ((N.EACH_LEFT, "left"), (N.EACH_RIGHT, "right")):
        body = seq(loop(side, inc(N.A, N.READ_I), set_(N.B, N.MIN, N.A, N.B)))
        yield Program(f"prefix_min/{seq_name}", f"Track the running {seq_name} sum in A and the smallest prefix sum including zero in B.",
                      "Return B.", body, (N.B,))
        for cmp, word in ((N.LT, "falls below"), (N.EQ, "equals")):
            body = seq(loop(side, conditional((cmp, N.READ_I, N.B), inc(N.A, N.ONE)), set_(N.B, N.READ_I)))
            words = f"Count when a {seq_name} value {word} the preceding value, starting from zero. Store the count in A."
            yield Program(f"transitions/{seq_name}/{word}", words, "Return A.", body, (N.A,))
        body = seq(loop(side, conditional((N.GT, N.READ_I, N.ZERO), inc(N.A, N.ONE), set_(N.A, N.ZERO))))
        yield Program(f"final_run/{seq_name}", f"Measure the length of the final run of positive {seq_name} entries.",
                      "Return A.", body, (N.A,))
    for op, (side, word, size) in product(
        OPERATIONS, ((N.EACH_LEFT, "left", N.SIZE_LEFT), (N.EACH_RIGHT, "right", N.SIZE_RIGHT))
    ):
        body = seq(statistic(side, op, N.A))
        goal = f"For the {word} list, {OPERATIONS[op][0]} into A."
        yield Program(f"with_length/{word}/{op}", goal, f"Return A plus the length of the {word} list.",
                      body, (N.PLUS, N.A, size))


FRESH = (
    Program("prefix_peak", "Track the running left sum in A and the largest prefix sum including zero in B.", "Return B.",
            seq(loop(N.EACH_LEFT, inc(N.A, N.READ_I), set_(N.B, N.MAX, N.A, N.B))), (N.B,),
            lambda a, b: max(accumulate(a, initial=0))),
    Program("rises", "Count when a left value rises above the preceding value, starting from zero. Store the count in A.", "Return A.",
            seq(loop(N.EACH_LEFT, conditional((N.GT, N.READ_I, N.B), inc(N.A, N.ONE)), set_(N.B, N.READ_I))), (N.A,),
            lambda a, b: sum(y > x for x, y in zip([0, *a], a))),
    Program("longest_run", "Find the longest run of positive left entries. Count the current run in A and track the longest in B.", "Return B.",
            seq(loop(N.EACH_LEFT, conditional((N.GT, N.READ_I, N.ZERO), inc(N.A, N.ONE), set_(N.A, N.ZERO)),
                     set_(N.B, N.MAX, N.A, N.B))), (N.B,),
            lambda a, b: max((sum(1 for _ in run) for sign, run in groupby(a, key=lambda x: x > 0) if sign), default=0)),
    Program("dominance", "Count left values strictly greater than every right value. Empty right lists qualify each left value.", "Return A.",
            seq(loop(N.EACH_LEFT, set_(N.B, N.ZERO),
                     loop(N.EACH_RIGHT, conditional((N.GT, N.READ_I, N.READ_J), inc(N.B, N.ONE))),
                     conditional((N.EQ, N.B, N.SIZE_RIGHT), inc(N.A, N.ONE)))), (N.A,),
            lambda a, b: sum(all(x > y for y in b) for x in a)),
)
DEV = tuple(existing(pair) for pair in WITHHELD)
# Keep multiple wordings for identical trees, but count only distinct trees in the audit.
TRAINING = (*[existing(pair) for pair in TRAIN if not pair[0].startswith("compat")], *combinations())


@cache
def compile_program(tree):
    module = ast.parse("def candidate(x_values, y_values): pass")
    module.body[0].body = build(*tree, "x_values", "y_values").body
    namespace = {"__builtins__": {"min": min, "max": max, "abs": abs, "len": len, "range": range}}
    exec(compile(ast.fix_missing_locations(module), "<fixture-ast>", "exec"), namespace)
    return namespace["candidate"]


@dataclass(frozen=True)
class Challenge(ProgramTask):
    program: Program = None

    @property
    def instruction(self):
        symbol = self.layout[self.file][self.slot]
        return f"Repair {symbol} in {FILES[self.file]}. {self.program.goal}\n{self.program.returns}"

    def expected_value(self, a, b, reviewed):
        return self.program.oracle(a, b) if self.program.oracle else compile_program(self.program.tree)(a, b)


def challenge(seed, program, split="names"):
    task = make_task(seed, split="seen")
    if split == "validation":
        base = generate(seed, "validation_names")
    elif split == "train":
        base = generate(seed, "augmented")
    else:
        base = generate(seed, "names")
    return Challenge(**{**vars(task), **vars(base)}, program=program)


def audit():
    bank = case_bank(772_661, 160)
    trees = {program.tree for program in TRAINING}
    primitive = {node for tree in trees for part in tree for node in part}
    signatures = {tuple(compile_program(tree)(a, b) for a, b in bank) for tree in trees}
    rows = {}
    for program in (*DEV, *FRESH):
        expected = program.oracle or compile_program(program.tree)
        signature = tuple(expected(a, b) for a, b in bank)
        assert not program.oracle or signature == tuple(compile_program(program.tree)(a, b) for a, b in bank)
        missing = {node.name for part in program.tree for node in part if node not in primitive}
        assert program.tree not in trees and signature not in signatures and not missing, (program.name, missing)
        rows[program.name] = {"ast_in_training": False, "matching_training_behavior": False, "unseen_productions": sorted(missing)}
    return {"unique_training_trees": len(trees), "oracle_cases": len(bank), "held_out": rows}
