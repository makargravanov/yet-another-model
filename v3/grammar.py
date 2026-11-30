"""Prefix productions for a bounded subset of Python's AST."""

import ast
from enum import IntEnum


class Node(IntEnum):
    PAD = 0
    START = 1
    RETURN = 2
    BIND_RETURN = 3
    LEFT = 4
    RIGHT = 5
    ZERO = 6
    ONE = 7
    TWO = 8
    THREE = 9
    FIVE = 10
    SEVEN = 11
    ADD = 12
    SUB = 13
    MUL = 14
    MIN = 15
    MAX = 16
    IF_LT = 17
    HOLE = 18


CONSTANTS = dict(zip((Node.ZERO, Node.ONE, Node.TWO, Node.THREE, Node.FIVE, Node.SEVEN), (0, 1, 2, 3, 5, 7), strict=True))
BY_VALUE = {value: node for node, value in CONSTANTS.items()}
BINOPS = {Node.ADD: ast.Add, Node.SUB: ast.Sub, Node.MUL: ast.Mult}
CALLS = {Node.MIN: "min", Node.MAX: "max"}
ROOTS = (Node.RETURN, Node.BIND_RETURN)
LEAVES = (Node.LEFT, Node.RIGHT, *CONSTANTS)
EXPRESSIONS = (*LEAVES, *BINOPS, *CALLS, Node.IF_LT)
ARITY = {
    **dict.fromkeys(ROOTS, 1), **dict.fromkeys(LEAVES, 0),
    **dict.fromkeys((*BINOPS, *CALLS), 2), Node.IF_LT: 4, Node.HOLE: 0,
}
MAX_DEPTH = 5
MAX_NODES = 21
OUTER_NODES = 14
INNER_NODES = 7


class Prefix:
    """Track unresolved tree positions and reserve enough budget to close all of them."""

    def __init__(self, *, root=True, hole=False, max_depth=MAX_DEPTH, max_nodes=MAX_NODES):
        self.pending = [0]
        self.nodes = []
        self.root = root
        self.needs_hole = hole
        self.max_depth = max_depth
        self.max_nodes = max_nodes

    def allowed(self):
        depth = self.pending[-1]
        spare = self.max_nodes - len(self.nodes) - len(self.pending)
        if self.root and not self.nodes:
            choices = ROOTS
        elif self.needs_hole:
            choices = (*EXPRESSIONS, Node.HOLE)
            if len(self.pending) == 1:
                choices = tuple(node for node in choices if ARITY[node] or node == Node.HOLE)
        else:
            choices = EXPRESSIONS
        return tuple(node for node in choices if ARITY[node] <= spare and (depth < self.max_depth or not ARITY[node]))

    def append(self, node):
        if not self.pending or node not in self.allowed():
            raise ValueError(f"Unexpected AST production {node}")
        node = Node(node)
        depth = self.pending.pop()
        self.pending.extend([depth + 1] * ARITY[node])
        self.nodes.append(node)
        if node == Node.HOLE:
            self.needs_hole = False


def build_tree(nodes, left, right):
    prefix = Prefix()
    for node in nodes:
        prefix.append(node)
    if prefix.pending:
        raise ValueError("Incomplete AST")
    productions = iter(prefix.nodes)
    root = next(productions)

    def name(identifier, context=ast.Load):
        return ast.Name(id=identifier, ctx=context())

    def expression():
        kind = next(productions)
        if kind in CONSTANTS:
            return ast.Constant(CONSTANTS[kind])
        if kind in (Node.LEFT, Node.RIGHT):
            return name(left if kind == Node.LEFT else right)
        if kind in BINOPS:
            return ast.BinOp(left=expression(), op=BINOPS[kind](), right=expression())
        if kind in CALLS:
            return ast.Call(func=name(CALLS[kind]), args=[expression(), expression()], keywords=[])
        a, b, yes, no = (expression() for _ in range(4))
        return ast.IfExp(test=ast.Compare(left=a, ops=[ast.Lt()], comparators=[b]), body=yes, orelse=no)

    result = expression()
    if root == Node.RETURN:
        body = [ast.Return(value=result)]
    else:
        local = "result_" + left
        if local in (left, right):
            raise ValueError("Local name collides with an argument")
        body = [ast.Assign(targets=[name(local, ast.Store)], value=result), ast.Return(value=name(local))]
    return ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
