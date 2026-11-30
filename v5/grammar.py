"""Scoped prefix productions for integer programs over two input lists."""

import ast
from enum import IntEnum
from functools import cache
from math import inf


class Node(IntEnum):
    PAD = 0
    START = 1
    END = 2
    SEQ = 3
    SET = 4
    INC = 5
    EACH_LEFT = 6
    EACH_RIGHT = 7
    IF = 8
    IF_ELSE = 9
    A = 10
    B = 11
    C = 12
    ZERO = 13
    ONE = 14
    TWO = 15
    PLUS = 16
    MINUS = 17
    ABS = 18
    MIN = 19
    MAX = 20
    SIZE_LEFT = 21
    SIZE_RIGHT = 22
    READ_I = 23
    READ_J = 24
    READ_K = 25
    INDEX_I = 26
    INDEX_J = 27
    INDEX_K = 28
    LT = 29
    GT = 30
    EQ = 31
    AND = 32
    OR = 33


LOCALS = {Node.A: "acc_a", Node.B: "acc_b", Node.C: "acc_c"}
INDICES = ("index_i", "index_j", "index_k")
READS = (Node.READ_I, Node.READ_J, Node.READ_K)
INDEXES = (Node.INDEX_I, Node.INDEX_J, Node.INDEX_K)
CONSTANTS = {Node.ZERO: 0, Node.ONE: 1, Node.TWO: 2}
COMPARE = {Node.LT: ast.Lt, Node.GT: ast.Gt, Node.EQ: ast.Eq}
BOOL = {Node.AND: ast.And, Node.OR: ast.Or}
RULES = {
    "block": {Node.END: (), Node.SEQ: ("statement", "block")},
    "statement": {
        Node.SET: ("variable", "number"), Node.INC: ("variable", "number"),
        Node.EACH_LEFT: ("block",), Node.EACH_RIGHT: ("block",),
        Node.IF: ("condition", "block"), Node.IF_ELSE: ("condition", "block", "block"),
    },
    "variable": dict.fromkeys(LOCALS, ()),
    "number": {
        **dict.fromkeys((*LOCALS, *CONSTANTS, Node.SIZE_LEFT, Node.SIZE_RIGHT, *READS, *INDEXES), ()),
        **dict.fromkeys((Node.PLUS, Node.MINUS, Node.MIN, Node.MAX), ("number", "number")),
        Node.ABS: ("number",),
    },
    "condition": {
        **dict.fromkeys(COMPARE, ("number", "number")),
        **dict.fromkeys(BOOL, ("condition", "condition")),
    },
}
LOOPS = {Node.EACH_LEFT: 0, Node.EACH_RIGHT: 1}
MAX_BODY = 58
MAX_RESULT = 12
MAX_DEPTH = 14


def choices(kind, scope):
    for node, children in RULES[kind].items():
        if node in READS and READS.index(node) >= scope:
            continue
        if node in INDEXES and INDEXES.index(node) >= scope:
            continue
        if node in LOOPS and scope == len(INDICES):
            continue
        child_scope = scope + int(node in LOOPS)
        yield node, tuple((child, child_scope) for child in children)


@cache
def minimum(kind, scope, depth):
    if depth < 0:
        return inf
    return min(1 + sum(minimum(child, nested, depth - 1) for child, nested in children)
               for _, children in choices(kind, scope))


class Prefix:
    def __init__(self, kind, budget, *, scope=0, depth=MAX_DEPTH):
        self.budget = budget
        self.pending = [(kind, scope, depth)]
        self.nodes = []

    def allowed(self):
        if not self.pending:
            return {}
        kind, scope, depth = self.pending[-1]
        spare = self.budget - len(self.nodes) - 1 - sum(minimum(*slot) for slot in self.pending[:-1])
        return {
            node: tuple((child, nested, depth - 1) for child, nested in children)
            for node, children in choices(kind, scope)
            if sum(minimum(child, nested, depth - 1) for child, nested in children) <= spare
        }

    def append(self, node):
        valid = self.allowed()
        if node not in valid:
            raise ValueError(f"Unexpected AST token {node}")
        self.pending.pop()
        self.pending.extend(reversed(valid[node]))
        self.nodes.append(Node(node))


def parse(tokens, kind, budget):
    prefix = Prefix(kind, budget)
    for token in tokens:
        prefix.append(token)
    if prefix.pending:
        raise ValueError("Incomplete AST")
    stream = iter(prefix.nodes)

    def visit(slot):
        node = next(stream)
        return node, tuple(visit(child) for child in RULES[slot][node])

    return visit(kind)


def build(body, result, left, right):
    if len({left, right, *LOCALS.values(), *INDICES}) != 8:
        raise ValueError("Argument collides with a local name")
    sequences = (left, right)

    def name(identifier, store=False):
        return ast.Name(id=identifier, ctx=ast.Store() if store else ast.Load())

    def call(identifier, *args):
        return ast.Call(func=name(identifier), args=list(args), keywords=[])

    def emit(tree, scope=()):
        node, children = tree
        if node in LOOPS:
            seq = sequences[LOOPS[node]]
            index = INDICES[len(scope)]
            body = emit(children[0], (*scope, seq))
            return ast.For(
                target=name(index, True), iter=call("range", call("len", name(seq))),
                body=body or [ast.Pass()], orelse=[],
            )
        parts = [emit(child, scope) for child in children]
        if node == Node.END:
            return []
        if node == Node.SEQ:
            return [parts[0], *parts[1]]
        if node == Node.SET:
            return ast.Assign(targets=[name(parts[0].id, True)], value=parts[1])
        if node == Node.INC:
            return ast.AugAssign(target=name(parts[0].id, True), op=ast.Add(), value=parts[1])
        if node in (Node.IF, Node.IF_ELSE):
            return ast.If(test=parts[0], body=parts[1] or [ast.Pass()], orelse=parts[2] if len(parts) == 3 else [])
        if node in LOCALS:
            return name(LOCALS[node])
        if node in CONSTANTS:
            return ast.Constant(CONSTANTS[node])
        if node in (Node.PLUS, Node.MINUS):
            return ast.BinOp(left=parts[0], op=(ast.Add() if node == Node.PLUS else ast.Sub()), right=parts[1])
        if node in (Node.ABS, Node.MIN, Node.MAX):
            return call(node.name.lower(), *parts)
        if node in (Node.SIZE_LEFT, Node.SIZE_RIGHT):
            return call("len", name(sequences[int(node == Node.SIZE_RIGHT)]))
        if node in READS:
            level = READS.index(node)
            return ast.Subscript(value=name(scope[level]), slice=name(INDICES[level]), ctx=ast.Load())
        if node in INDEXES:
            return name(INDICES[INDEXES.index(node)])
        if node in COMPARE:
            return ast.Compare(left=parts[0], ops=[COMPARE[node]()], comparators=[parts[1]])
        if node in BOOL:
            return ast.BoolOp(op=BOOL[node](), values=parts)
        raise ValueError(f"Unexpected AST token {node}")

    suite = [ast.Assign(targets=[name(local, True)], value=ast.Constant(0)) for local in LOCALS.values()]
    suite += emit(parse(body, "block", MAX_BODY))
    suite.append(ast.Return(value=emit(parse(result, "number", MAX_RESULT))))
    return ast.fix_missing_locations(ast.Module(body=suite, type_ignores=[]))
