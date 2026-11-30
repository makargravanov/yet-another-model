"""Typed prefix grammar for bounded list-processing functions."""

import ast
from enum import IntEnum
from functools import cache
from math import inf


class Node(IntEnum):
    PAD = 0
    START = 1
    PROGRAM = 2
    SEED_HOLE = 3
    FOR = 4
    GUARD = 5
    BRANCH = 6
    UPDATE_HOLE = 7
    BREAK = 8
    CONTINUE = 9
    RETURN = 10
    RETURN_PLUS = 11
    REDUCER = 12
    ADD_INTO = 13
    MUL_INTO = 14
    LT = 15
    GT = 16
    LE = 17
    GE = 18
    EQ = 19
    NE = 20
    AND = 21
    OR = 22
    NOT = 23
    ITEM = 24
    LIMIT = 25
    PLUS = 26
    ZERO = 27
    ONE = 28
    TWO = 29
    THREE = 30
    FIVE = 31
    SEVEN = 32


CONSTANTS = dict(zip((Node.ZERO, Node.ONE, Node.TWO, Node.THREE, Node.FIVE, Node.SEVEN), (0, 1, 2, 3, 5, 7), strict=True))
BY_VALUE = {value: node for node, value in CONSTANTS.items()}
COMPARISONS = {Node.LT: ast.Lt, Node.GT: ast.Gt, Node.LE: ast.LtE, Node.GE: ast.GtE, Node.EQ: ast.Eq, Node.NE: ast.NotEq}
BOOLEAN = {Node.AND: ast.And, Node.OR: ast.Or}
RULES = {
    "program": {Node.PROGRAM: ("seed", "loop", "return")},
    "seed": {Node.SEED_HOLE: ()},
    "loop": {Node.FOR: ("active",)},
    "active": {
        Node.UPDATE_HOLE: (), Node.GUARD: ("predicate", "active"),
        Node.BRANCH: ("predicate", "active", "else"),
    },
    "else": {Node.BREAK: (), Node.CONTINUE: ()},
    "return": {Node.RETURN: (), Node.RETURN_PLUS: ("literal",)},
    "reducer": {Node.REDUCER: ("literal", "update")},
    "update": {Node.ADD_INTO: ("number",), Node.MUL_INTO: ("number",)},
    "predicate": {
        **dict.fromkeys(COMPARISONS, ("number", "number")),
        **dict.fromkeys(BOOLEAN, ("predicate", "predicate")),
        Node.NOT: ("predicate",),
    },
    "number": {**dict.fromkeys((Node.ITEM, Node.LIMIT, *CONSTANTS), ()), Node.PLUS: ("number", "number")},
    "literal": dict.fromkeys(CONSTANTS, ()),
}
OUTER_SIZE = 30
INNER_SIZE = 12


@cache
def minimum(kind, depth):
    if depth < 0:
        return inf
    return min(1 + sum(minimum(child, depth - 1) for child in children) for children in RULES[kind].values())


class Prefix:
    """Reserve enough room to close every typed position in the tree."""

    def __init__(self, kind, budget, depth):
        self.kind = kind
        self.budget = budget
        self.pending = [(kind, depth)]
        self.nodes = []

    def allowed(self):
        if not self.pending:
            return ()
        kind, depth = self.pending[-1]
        reserved = sum(minimum(slot, height) for slot, height in self.pending[:-1])
        spare = self.budget - len(self.nodes) - reserved - 1
        return tuple(
            node for node, children in RULES[kind].items()
            if sum(minimum(child, depth - 1) for child in children) <= spare
        )

    def append(self, node):
        if node not in self.allowed():
            raise ValueError(f"Unexpected production {node}")
        node = Node(node)
        kind, depth = self.pending.pop()
        self.pending.extend((child, depth - 1) for child in reversed(RULES[kind][node]))
        self.nodes.append(node)


def parse(nodes, kind, budget):
    prefix = Prefix(kind, budget, 7)
    for node in nodes:
        prefix.append(node)
    if prefix.pending:
        raise ValueError("Incomplete AST fragment")
    values = iter(prefix.nodes)

    def visit(slot):
        node = next(values)
        return node, tuple(visit(child) for child in RULES[slot][node])

    return visit(kind)


def build_tree(outer, inner, sequence, limit):
    _, (initial, update) = parse(inner, "reducer", INNER_SIZE)
    program = parse(outer, "program", OUTER_SIZE)
    item, acc = "item_" + sequence, "result_" + sequence
    if len({sequence, limit, item, acc}) != 4:
        raise ValueError("Generated local name collides with an argument")

    def name(identifier, store=False):
        return ast.Name(id=identifier, ctx=ast.Store() if store else ast.Load())

    def emit(tree):
        node, children = tree
        parts = [emit(child) for child in children]
        if node in CONSTANTS:
            return ast.Constant(CONSTANTS[node])
        if node == Node.ITEM:
            return name(item)
        if node == Node.LIMIT:
            return name(limit)
        if node == Node.PLUS:
            return ast.BinOp(left=parts[0], op=ast.Add(), right=parts[1])
        if node in COMPARISONS:
            return ast.Compare(left=parts[0], ops=[COMPARISONS[node]()], comparators=[parts[1]])
        if node in BOOLEAN:
            return ast.BoolOp(op=BOOLEAN[node](), values=parts)
        if node == Node.NOT:
            return ast.UnaryOp(op=ast.Not(), operand=parts[0])
        if node in (Node.ADD_INTO, Node.MUL_INTO):
            op = ast.Add() if node == Node.ADD_INTO else ast.Mult()
            return ast.AugAssign(target=name(acc, store=True), op=op, value=parts[0])
        if node == Node.SEED_HOLE:
            return ast.Assign(targets=[name(acc, store=True)], value=emit(initial))
        if node == Node.UPDATE_HOLE:
            return emit(update)
        if node == Node.BREAK:
            return ast.Break()
        if node == Node.CONTINUE:
            return ast.Continue()
        if node == Node.FOR:
            return ast.For(target=name(item, store=True), iter=name(sequence), body=parts, orelse=[])
        if node in (Node.GUARD, Node.BRANCH):
            return ast.If(test=parts[0], body=parts[1:2], orelse=parts[2:])
        if node == Node.RETURN:
            return ast.Return(value=name(acc))
        if node == Node.RETURN_PLUS:
            return ast.Return(value=ast.BinOp(left=name(acc), op=ast.Add(), right=parts[0]))
        if node == Node.PROGRAM:
            return ast.Module(body=parts, type_ignores=[])
        raise ValueError(f"Unexpected AST production {node}")

    return ast.fix_missing_locations(emit(program))
