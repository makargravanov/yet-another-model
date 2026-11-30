"""Contrasts that change data dependencies while retaining the same primitives."""

from itertools import accumulate, groupby, product

from grammar import Node as N
from programs import Program, TRAINING as V6_TRAINING, compile_program
from tasks import case_bank, conditional, inc, loop, seq, set_


def update_order(update, observer, before):
    return (observer, update) if before else (update, observer)


def prefix(side, value, extreme, before, reset=None):
    update = inc(N.A, *value)
    observe = set_(N.B, extreme, N.B, N.A)
    body = update_order(update, observe, before)
    if reset:
        body = ((N.IF_ELSE, *reset, *seq(set_(N.A, N.ZERO)), *seq(*body)),)
    return seq(loop(side, *body))


def rises(side, cmp, contribution, start=N.ZERO):
    guard = (cmp, N.READ_I, N.B)
    body = loop(side, conditional(guard, inc(N.A, *contribution)), set_(N.B, N.READ_I))
    return seq(set_(N.B, start), body) if start != N.ZERO else seq(body)


def exceed(side, value, comparison, observed, before):
    observe = conditional((comparison, *observed, N.A), inc(N.B, N.ONE))
    return seq(loop(side, *update_order(inc(N.A, *value), observe, before)))


SIDES = ((N.EACH_LEFT, "left"), (N.EACH_RIGHT, "right"))
VALUES = (((N.READ_I,), "the element"), ((N.ABS, N.READ_I), "the absolute value of the element"), ((N.ONE,), "one"))
EXTREMA = ((N.MIN, "minimum"), (N.MAX, "maximum"))
RESETS = (((N.LT, N.READ_I, N.ZERO), "negative"), ((N.EQ, N.READ_I, N.ZERO), "zero"))


def contrasts():
    for (side, side_word), (value, value_word), (extreme, extreme_word), (reset, reset_word) in product(
        SIDES, VALUES, EXTREMA, ((None, ""), *RESETS)
    ):
        for before in (False, True):
            order = "before" if before else "after"
            extra = f" On a {reset_word} entry, reset A to zero and skip both updates." if reset else ""
            goal = (f"Scan the {side_word} list. Add {value_word} to A. "
                    f"Update B with the {extreme_word} of B and A {order} adding to A.{extra}")
            name = f"extreme/{side_word}/{value[0].name}/{extreme_word}/{reset_word or 'none'}/{order}"
            yield Program(name, goal, "Return B.", prefix(side, value, extreme, before, reset), (N.B,))
    for (side, side_word), (cmp, cmp_word), (contribution, contribution_word), start in product(
        SIDES, ((N.GT, "above"), (N.LT, "below"), (N.EQ, "equal to")),
        (((N.ONE,), "one"), ((N.ABS, N.MINUS, N.READ_I, N.B), "the absolute difference")),
        (N.ZERO, N.TWO),
    ):
        initial = "zero" if start == N.ZERO else "two"
        goal = (f"Scan the {side_word} list. Add {contribution_word} to A when the element is {cmp_word} "
                f"the preceding value. Treat {initial} as the value before the first element.")
        name = f"transition/{side_word}/{cmp.name}/{contribution[0].name}/{initial}"
        yield Program(name, goal, "Return A.", rises(side, cmp, contribution, start), (N.A,))
    for (side, side_word), (value, value_word), (cmp, cmp_word), (observed, observed_word) in product(
        SIDES, VALUES, ((N.GT, "greater than"), (N.LT, "less than")),
        (((N.READ_I,), "the element"), ((N.ZERO,), "zero"), ((N.TWO,), "two"))
    ):
        for before in (False, True):
            order = "before" if before else "after"
            goal = (f"Scan the {side_word} list. Add {value_word} to A. Count in B when {observed_word} "
                    f"is {cmp_word} A {order} adding to A.")
            name = f"exceed/{side_word}/{value[0].name}/{cmp.name}/{observed[0].name}/{order}"
            yield Program(name, goal, "Return B.", exceed(side, value, cmp, observed, before), (N.B,))


def max_before(values):
    return max(list(accumulate(values, initial=0))[:-1], default=0)


def drawdown(values):
    totals = list(accumulate(values, initial=0))
    peaks = accumulate(totals, max)
    return max(peak - total for peak, total in zip(peaks, totals, strict=True))


FRESH = (
    Program("peak_before", "Scan the left list. Add each signed element to A. Track the maximum in B using the value of A before adding.",
            "Return B.", prefix(N.EACH_LEFT, (N.READ_I,), N.MAX, True), (N.B,), lambda a, b: max_before(a)),
    Program("reset_peak_before", "Scan the left list. Reset A on negative entries. For the other entries track the maximum prefix sum in B before adding the current value.",
            "Return B.", prefix(N.EACH_LEFT, (N.READ_I,), N.MAX, True, (N.LT, N.READ_I, N.ZERO)), (N.B,),
            lambda a, b: max((max_before(run) for positive, run in groupby(a, key=lambda x: x >= 0) if positive), default=0)),
    Program("upward_distance", "Scan the left list. In A, add how far the current element rises above the preceding value whenever it rises. Start from zero.",
            "Return A.", rises(N.EACH_LEFT, N.GT, (N.MINUS, N.READ_I, N.B)), (N.A,),
            lambda a, b: sum(max(y - x, 0) for x, y in zip([0, *a], a))),
    Program("current_above_updated", "Scan the left list. Add the element to A, then count in B if that element is greater than the updated running sum.",
            "Return B.", exceed(N.EACH_LEFT, (N.READ_I,), N.GT, (N.READ_I,), False), (N.B,),
            lambda a, b: sum(prefix < 0 for prefix in list(accumulate(a, initial=0))[:-1])),
)
STRUCTURAL = (
    Program(
        "drawdown",
        "Scan the left list. Track its running sum, the largest sum so far, and the largest drop from that past peak. Start at zero.",
        "Return the largest drop in C.",
        seq(loop(N.EACH_LEFT, inc(N.A, N.READ_I), set_(N.B, N.MAX, N.B, N.A),
                 set_(N.C, N.MAX, N.C, N.MINUS, N.B, N.A))), (N.C,),
        lambda a, b: drawdown(a),
    ),
    Program(
        "nested_prefix_peak",
        "For each left value, scan the right list from a fresh subtotal. Add left minus right at each step. Find the largest subtotal over all such prefixes.",
        "Return the largest subtotal in A.",
        seq(loop(N.EACH_LEFT, set_(N.B, N.ZERO), loop(N.EACH_RIGHT,
            inc(N.B, N.MINUS, N.READ_I, N.READ_J), set_(N.A, N.MAX, N.A, N.B)))), (N.A,),
        lambda a, b: max((max(accumulate((x - y for y in b), initial=0)) for x in a), default=0),
    ),
)


AUDIT_BANK = case_bank(990_717, 160)


def behavior(tree):
    execute = compile_program(tree)
    return tuple(execute(a, b) for a, b in AUDIT_BANK)


def make_catalog():
    heldout = {tuple(program.oracle(a, b) for a, b in AUDIT_BANK) for program in FRESH}
    for program in FRESH:
        assert behavior(program.tree) == tuple(program.oracle(a, b) for a, b in AUDIT_BANK), program.name
    for program in V6_TRAINING:
        assert behavior(program.tree) not in heldout, f"v6 checkpoint saw an equivalent program: {program.name}"
    new = tuple(program for program in contrasts() if behavior(program.tree) not in heldout)
    return (*V6_TRAINING, *new), new


def audit(catalog, scans):
    old_trees = {program.tree for program in V6_TRAINING}
    new_trees = {program.tree for program in catalog}
    signatures = {behavior(tree) for tree in new_trees}
    primitive = {node for tree in new_trees for part in tree for node in part}
    rows = {}
    for program in (*FRESH, *STRUCTURAL):
        assert program.tree not in new_trees and behavior(program.tree) not in signatures
        assert behavior(program.tree) == tuple(program.oracle(a, b) for a, b in AUDIT_BANK), program.name
        missing = {node.name for part in program.tree for node in part if node not in primitive}
        assert not missing, (program.name, missing)
        rows[program.name] = {"ast_in_training": False, "matching_training_behavior": False,
                              "new_primitives": []}
    return {"v6_training_trees": len(old_trees), "training_trees": len(new_trees),
            "scan_training_trees": len({p.tree for p in scans}), "oracle_cases": len(AUDIT_BANK),
            "withheld": rows}


def matched_pairs(scans):
    index = {program.name: program for program in scans}
    pairs = []
    for program in scans:
        if not program.name.endswith("/before"):
            continue
        counterpart = index.get(program.name.removesuffix("/before") + "/after")
        if counterpart is not None and behavior(program.tree) != behavior(counterpart.tree):
            pairs.append((program, counterpart))
    return pairs
