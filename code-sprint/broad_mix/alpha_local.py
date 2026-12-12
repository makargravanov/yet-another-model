"""Conservative, train-only alpha renaming for the bounded Python grammar."""
from __future__ import annotations

import ast
import builtins
import copy
import re

from benchmark.evaluate import same_value
from benchmark.guard import Interpreter, prepare

BUILTIN_NAMES = frozenset(vars(builtins))
CHECK_ERRORS = (ValueError, SyntaxError, ArithmeticError, LookupError, TypeError, RecursionError)


class Skip(ValueError):
    """The entire row remains unchanged, with the supplied reason."""


def select_names(fn, prompt):
    """Accept only disjoint, unambiguous binding scopes; never change parameters."""
    args = [a.arg for a in fn.args.args]
    signature = f"Implement the Python function {fn.name}({', '.join(args)})."
    header, separator, prose = prompt.partition("\n")
    if header != signature or not separator:
        raise Skip("signature")
    nodes = list(ast.walk(fn))
    names = [x for x in nodes if isinstance(x, ast.Name)]
    stores = sorted((x for x in names if isinstance(x.ctx, ast.Store)),
                    key=lambda x: (x.lineno, x.col_offset))
    params = set(args)
    check_scopes(nodes, names, stores, params)
    locals_ = list(dict.fromkeys(x.id for x in stores if x.id not in params))
    if not locals_:
        raise Skip("no_locals")

    calls = {n.func.id for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    method_names = {n.attr for n in nodes if isinstance(n, ast.Attribute)}
    reserved = params | calls | method_names | {fn.name} | BUILTIN_NAMES
    if set(locals_) & reserved:
        raise Skip("reserved_binding")
    if {n.id for n in names} - params - set(locals_) - calls:
        raise Skip("unresolved_global")
    if any(re.fullmatch("v[0-9]+", name) for name in locals_):
        raise Skip("existing_slot")

    mentioned = set(re.findall(r"\w+", prose.casefold()))
    for node in nodes:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            mentioned.update(re.findall(r"\w+", node.value.casefold()))
    if any(n.casefold() in mentioned for n in locals_):
        raise Skip("mentioned_name")

    # Different slots for all bindings; new spellings never capture an existing
    # name, refer to a builtin or acquire special meaning from the specification.
    rename = {}
    slot = 0
    for name in locals_:
        while f"v{slot}" in reserved or f"v{slot}" in mentioned:
            slot += 1
        rename[name] = f"v{slot}"
        slot += 1
    return rename


def check_scopes(nodes, names, stores, params):
    """A comprehension iterable is evaluated *outside* its target's scope."""
    for comp in (node for node in nodes if isinstance(node, ast.ListComp)):
        if any(isinstance(n, ast.ListComp) and n is not comp for n in ast.walk(comp)):
            raise Skip("nested_comprehension")
        gen, = comp.generators  # guard allows just one per comprehension
        key = gen.target.id
        if key in params or any(n.id == key and n is not gen.target for n in stores):
            raise Skip("shadowed_binding")
        allowed = {gen.target}
        for expr in (comp.elt, *gen.ifs):
            allowed.update(ast.walk(expr))
        if any(n.id == key and n not in allowed for n in names):
            raise Skip("outer_reference")


def rename_only(fn, mapping):
    changed = copy.deepcopy(fn)
    for node in ast.walk(changed):
        if isinstance(node, ast.Name):
            node.id = mapping.get(node.id, node.id)
    return changed


def candidate(fn, code, prompt):
    if ast.unparse(fn) != code:
        raise Skip("noncanonical_layout")
    mapping = select_names(fn, prompt)
    alternative = ast.unparse(rename_only(fn, mapping))
    parsed = prepare(alternative, fn.name)
    restored = rename_only(parsed, {new: old for old, new in mapping.items()})
    if ast.dump(restored) != ast.dump(fn):
        raise Skip("ast_roundtrip")
    return alternative, parsed, len(mapping)


def equivalent(left, right, cases):
    """Compare exact types and values, including nested elements, on every probe."""
    if type(cases) is not list or not 1 <= len(cases) <= 128:
        return False
    ok = True
    for case in cases:
        a = Interpreter(left, copy.deepcopy(case["args"])).run()
        b = Interpreter(right, copy.deepcopy(case["args"])).run()
        if not same_value(a, b) or not same_value(a, case["expected"]):
            ok = False
    return ok


def transform(row):
    """Never use cases to choose slot names or to repair a failed example."""
    if row["split"] != "train":
        raise ValueError("Alpha conversion accepts only explicit training rows")
    code = row["code"]
    try:
        fn = prepare(code, row["entry_point"])
        try:
            alternative, other, count = candidate(fn, code, row["prompt"])
            reason = "changed"
        except Skip as exc:
            alternative, other, count = code, fn, 0
            reason = str(exc)
        if not equivalent(fn, other, row["cases"]):
            return row, "unverified", 0
    except CHECK_ERRORS:
        return row, "unverified", 0
    return dict(row, code=alternative), reason, count
