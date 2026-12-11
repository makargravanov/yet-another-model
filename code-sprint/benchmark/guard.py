"""A small, bounded expression interpreter, not a way to run arbitrary Python.

Only literal data and a fixed grammar have semantics. We never load the source as
a module, run compiled candidate code, or look up candidate-controlled attributes.
"""
from __future__ import annotations

import ast
import math
import operator
import warnings

MAX_SOURCE = 2048
MAX_NODES = 160
MAX_DEPTH = 24
MAX_STEPS = 3000
MAX_ITEMS = 128
MAX_TEXT = 256
MAX_BITS = 96
MAX_VALUE = 512


class Rejected(ValueError):
    """Source or data outside the supported language."""


class Limit(Rejected):
    """Resource budget exhausted."""


def check(condition):
    if not condition:
        raise Rejected()


def value_cost(value, depth=0):
    """Whitelist primitive types and bound the whole value, not just each level."""
    if depth > 4:
        raise Limit()
    kind = type(value)
    if kind is int:
        check(value.bit_length() <= MAX_BITS)
    elif kind is float:
        check(math.isfinite(value) and abs(value) <= 1e30)
    elif kind is str:
        check(len(value) <= MAX_TEXT)
        return 1 + len(value)
    elif kind in (list, tuple, set):
        check(len(value) <= MAX_ITEMS)
        budget = 1
        for child in value:
            budget += value_cost(child, depth + 1)
            if budget > MAX_VALUE:
                raise Limit()
        return budget
    elif kind is range:
        check(len(value) <= MAX_ITEMS)
    else:
        check(value is None or kind is bool)
    return 1


def bounded(value):
    value_cost(value)
    return value


BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}
COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}
# Trusted, explicitly enumerated call targets. No binding via candidate attributes.
BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "int": int, "len": len,
    "list": list, "max": max, "min": min, "range": range, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
}
METHODS = {
    str: {
        "lower": str.lower, "upper": str.upper, "strip": str.strip,
        "lstrip": str.lstrip, "rstrip": str.rstrip, "split": str.split,
        "join": str.join, "startswith": str.startswith, "endswith": str.endswith,
        "count": str.count, "index": str.index, "find": str.find,
        "isdigit": str.isdigit, "isalpha": str.isalpha, "isalnum": str.isalnum,
        "islower": str.islower, "isupper": str.isupper, "isspace": str.isspace,
    },
    list: {"count": list.count, "index": list.index},
    tuple: {"count": tuple.count, "index": tuple.index},
}
ALLOWED = {
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.If, ast.For, ast.Pass, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List,
    ast.Tuple, ast.Subscript, ast.Slice, ast.IfExp, ast.Call, ast.BinOp, ast.UnaryOp,
    ast.Compare, ast.BoolOp, ast.And, ast.Or, ast.ListComp, ast.comprehension,
    *BINARY, *UNARY, *COMPARE,
}
SEQUENCES = (str, list, tuple, range)
NUMBERS = (int, float, bool)


def binary(op, a, b):
    if op is ast.Mod:
        check(type(a) in NUMBERS and type(b) in NUMBERS)  # No string formatting.
    elif op is ast.Pow:
        check(type(a) in NUMBERS and type(b) is int and 0 <= b <= 16)
    elif op is ast.Mult:
        for x, scale in ((a, b), (b, a)):
            if type(x) in SEQUENCES:
                check(type(scale) is int and abs(scale) <= MAX_TEXT)
                check(len(x) * max(0, scale) <= MAX_TEXT)
    return bounded(BINARY[op](a, b))


def builtin(name, args):
    if name in ("list", "tuple", "str", "min", "max", "sum"):
        # Set iteration order is not a reproducible specification.
        check(not any(type(v) is set for v in args))
    if name == "sum":
        check(len(args) == 1 and type(args[0]) in SEQUENCES)
        check(all(type(x) in NUMBERS for x in args[0]))
    elif name == "str":
        check(len(args) == 1 and type(args[0]) in (*NUMBERS, str))
    elif name == "round":
        check(len(args) in (1, 2))
        if len(args) == 2:
            check(type(args[1]) is int and abs(args[1]) <= 32)
    return bounded(BUILTINS[name](*args))


def validate_tree(node, depth=0):
    if depth > MAX_DEPTH:
        raise Limit()
    check(type(node) in ALLOWED)
    if isinstance(node, ast.FunctionDef):
        check(depth == 0 and not (node.returns or node.decorator_list or getattr(node, "type_params", None)))
    elif isinstance(node, ast.arg):
        check(node.annotation is None)
    elif isinstance(node, ast.Assign):
        check(len(node.targets) == 1 and type(node.targets[0]) is ast.Name)
    elif isinstance(node, (ast.For, ast.AugAssign)):
        check(type(node.target) is ast.Name)
    elif isinstance(node, ast.ListComp):
        check(len(node.generators) == 1)
    elif isinstance(node, ast.comprehension):
        check(not node.is_async and type(node.target) is ast.Name)
    elif isinstance(node, ast.Name):
        check(not node.id.startswith("__") and node.id not in BUILTINS)
    elif isinstance(node, ast.Call):
        check(not node.keywords)
        if isinstance(node.func, ast.Name):
            check(node.func.id in BUILTINS)
        elif isinstance(node.func, ast.Attribute):
            check(any(node.func.attr in methods for methods in METHODS.values()))
            validate_tree(node.func.value, depth + 1)
        else:
            raise Rejected()
        for arg in node.args:
            validate_tree(arg, depth + 1)
        return
    elif isinstance(node, ast.Constant):
        bounded(node.value)
    for child in ast.iter_child_nodes(node):
        validate_tree(child, depth + 1)


def prepare(code, entry_point="solve"):
    if type(code) is not str or len(code) > MAX_SOURCE:
        raise Limit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        parsed = ast.parse(code)
    check(len(parsed.body) == 1 and type(parsed.body[0]) is ast.FunctionDef)
    fn = parsed.body[0]
    check(fn.name == entry_point and fn.name not in BUILTINS)
    args = fn.args
    check(not (args.defaults or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs))
    names = [arg.arg for arg in args.args]
    check(len(names) <= 8 and len(set(names)) == len(names))
    check(not any(n in BUILTINS or n.startswith("__") for n in names))
    check(sum(1 for _ in ast.walk(fn)) <= MAX_NODES)
    validate_tree(fn)
    return fn

_NO_RETURN = object()


class Interpreter:
    """Fresh local variables and shared work budget for a single call."""

    def __init__(self, fn, args):
        check(type(args) is list and len(args) == len(fn.args.args))
        self.remaining = MAX_STEPS
        self.env = {arg.arg: bounded(v) for arg, v in zip(fn.args.args, args)}
        self.body = fn.body

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise Limit()

    def run(self):
        result = self.block(self.body)
        return None if result is _NO_RETURN else result

    def block(self, body):
        for stmt in body:
            self.tick()
            result = _NO_RETURN
            if type(stmt) is ast.Return:
                return self.expr(stmt.value) if stmt.value else None
            if type(stmt) is ast.Assign:
                self.env[stmt.targets[0].id] = self.expr(stmt.value)
            elif type(stmt) is ast.AugAssign:
                old = self.env[stmt.target.id]
                check(type(old) in (*NUMBERS, str, tuple))  # No mutable aliases.
                self.env[stmt.target.id] = binary(type(stmt.op), old, self.expr(stmt.value))
            elif type(stmt) is ast.If:
                result = self.block(stmt.body if self.expr(stmt.test) else stmt.orelse)
            elif type(stmt) is ast.For:
                seq = self.expr(stmt.iter)
                check(type(seq) in SEQUENCES)
                for value in seq:
                    self.tick()
                    self.env[stmt.target.id] = value
                    result = self.block(stmt.body)
                    if result is not _NO_RETURN:
                        return result
                result = self.block(stmt.orelse)
            elif type(stmt) is not ast.Pass:
                raise Rejected()
            if result is not _NO_RETURN:
                return result
        return _NO_RETURN

    def comprehension(self, node):
        gen = node.generators[0]
        seq = self.expr(gen.iter)
        check(type(seq) in SEQUENCES)
        outer = self.env
        self.env = outer.copy()
        result = []
        cost = 1
        for item in seq:
            self.tick()
            self.env[gen.target.id] = item
            if all(self.expr(cond) for cond in gen.ifs):
                value = self.expr(node.elt)
                cost += value_cost(value)
                if cost > MAX_VALUE or len(result) >= MAX_ITEMS:
                    raise Limit()
                result.append(value)
        self.env = outer
        return result

    def expr(self, node):
        self.tick()
        op = type(node)
        if op is ast.Constant:
            return node.value
        if op is ast.Name:
            return self.env[node.id]
        if op is ast.BinOp:
            return binary(type(node.op), self.expr(node.left), self.expr(node.right))
        if op is ast.UnaryOp:
            return bounded(UNARY[type(node.op)](self.expr(node.operand)))
        if op is ast.IfExp:
            return self.expr(node.body if self.expr(node.test) else node.orelse)
        if op is ast.Compare:
            left = self.expr(node.left)
            for operator_node, right_node in zip(node.ops, node.comparators):
                right = self.expr(right_node)
                if not COMPARE[type(operator_node)](left, right):
                    return False
                left = right
            return True
        if op is ast.BoolOp:
            for item in node.values:
                value = self.expr(item)
                if bool(value) == isinstance(node.op, ast.Or):
                    break
            return value
        if op is ast.Subscript:
            seq = self.expr(node.value)
            check(type(seq) in SEQUENCES)
            if type(node.slice) is ast.Slice:
                parts = (node.slice.lower, node.slice.upper, node.slice.step)
                idx = slice(*(self.expr(part) if part else None for part in parts))
            else:
                idx = self.expr(node.slice)
            return bounded(seq[idx])
        if op in (ast.List, ast.Tuple):
            items = [self.expr(item) for item in node.elts]
            return bounded(items if op is ast.List else tuple(items))
        if op is ast.ListComp:
            return self.comprehension(node)
        if op is ast.Call:
            if type(node.func) is ast.Name:
                return builtin(node.func.id, [self.expr(arg) for arg in node.args])
            recv = self.expr(node.func.value)
            method = METHODS[type(recv)][node.func.attr]
            args = [self.expr(arg) for arg in node.args]
            return bounded(method(recv, *args))
        raise Rejected()
