"""Linear statement plans with lexical ENTRY and UPDATED register reads."""

from grammar import LOOPS, LOCALS, MAX_BODY, Node as N, Prefix, choices, parse


MAX_PLAN = 96
SOFT_LIMIT = 72
# These two existing vocabulary IDs have distinct meanings in expression and block positions.
ENTRY, UPDATED = N.END, N.SEQ
STATEMENTS = (N.SET, N.INC, N.EACH_LEFT, N.EACH_RIGHT, N.IF, N.IF_ELSE)


def flatten_block(statements):
    return tuple(token for statement in statements for token in (N.SEQ, *statement)) + (N.END,)


def encode(body):
    def expression(tree, written):
        token, children = tree
        if token in LOCALS:
            return (UPDATED if token in written else ENTRY, token)
        return (token, *(item for child in children for item in expression(child, written)))

    def block(tree, incoming):
        code = []
        written = set(incoming)
        while tree[0] != N.END:
            statement, tree = tree[1]
            token, children = statement
            code.append(token)
            if token in (N.SET, N.INC):
                variable = children[0][0]
                code.extend((variable, *expression(children[1], written)))
                written.add(variable)
            elif token in LOOPS:
                nested, _ = block(children[0], set())
                code.extend(nested)
            else:
                code.extend(expression(children[0], written))
                branch, then = block(children[1], written)
                code.extend(branch)
                if token == N.IF_ELSE:
                    branch, otherwise = block(children[2], written)
                    code.extend(branch)
                    written |= then & otherwise
        code.append(N.END)
        return tuple(code), written

    plan, _ = block(parse(body, "block", MAX_BODY), set())
    if len(plan) >= SOFT_LIMIT:
        raise ValueError("Reference plan exceeds its training budget")
    return plan


def grammar():
    """Yield the next admissible token set, then return the corresponding AST productions."""

    def expression(kind, written, scope, depth):
        base = tuple((node, children) for node, children in choices(kind, scope)
                     if node not in LOCALS and (depth or not children or kind == "condition"))
        if kind == "condition" and depth == 0:
            base = tuple((node, children) for node, children in base if all(child == "number" for child, _ in children))
        options = dict(base)
        reads = ()
        if kind == "number":
            reads = (*((ENTRY,) if len(written) < len(LOCALS) else ()), *((UPDATED,) if written else ()))
            # The first choice always closes a number without opening another slot.
        token = yield kind, (*options, *reads)
        if token in reads:
            variable = yield "read", tuple(var for var in LOCALS if (var in written) == (token == UPDATED))
            return (variable,)
        children = []
        for child, nested_scope in options[token]:
            children.extend((yield from expression(child, written, nested_scope, max(0, depth - 1))))
        return (token, *children)

    def block(incoming, scope, depth):
        written = set(incoming)
        statements = []
        while True:
            options = (N.END, N.SET, N.INC)
            if depth:
                options = (N.END, *tuple(node for node in STATEMENTS if node not in LOOPS or scope < 3))
            token = yield "statement", options
            if token == N.END:
                return flatten_block(statements), written
            if token in (N.SET, N.INC):
                variable = yield "write", tuple(LOCALS)
                value = yield from expression("number", written, scope, 4)
                statements.append((token, variable, *value))
                written.add(variable)
            elif token in LOOPS:
                nested, _ = yield from block(set(), scope + 1, depth - 1)
                statements.append((token, *nested))
            else:
                value = yield from expression("condition", written, scope, 4)
                branch, then = yield from block(written, scope, depth - 1)
                if token == N.IF_ELSE:
                    otherwise_branch, otherwise = yield from block(written, scope, depth - 1)
                    statements.append((token, *value, *branch, *otherwise_branch))
                    written |= then & otherwise
                else:
                    statements.append((token, *value, *branch))

    result, _ = yield from block(set(), 0, 5)
    return result


class Cursor:
    def __init__(self):
        self.machine = grammar()
        self.ast = Prefix("block", MAX_BODY)
        self.pending = self.allowed(next(self.machine))
        self.body = None
        self.length = 0

    def allowed(self, request):
        role, tokens = request
        allowed = self.ast.allowed()
        if role == "statement" and N.SEQ in allowed:
            trial = Prefix("block", MAX_BODY)
            trial.pending = self.ast.pending.copy()
            trial.nodes = self.ast.nodes.copy()
            trial.append(N.SEQ)
            legal = set(trial.allowed()) | ({N.END} if N.END in allowed else set())
        else:
            legal = set(allowed)
        if role == "number" and legal.intersection(LOCALS):
            legal.update((ENTRY, UPDATED))
        return role, tuple(token for token in tokens if token in legal)

    def append(self, token):
        if self.pending is None or token not in self.pending[1] or self.length >= MAX_PLAN:
            raise ValueError("Invalid plan production")
        role, _ = self.pending
        if role == "statement" and token != N.END:
            self.ast.append(N.SEQ)
        if role != "number" or token not in (ENTRY, UPDATED):
            self.ast.append(token)
        self.length += 1
        try:
            self.pending = self.allowed(self.machine.send(token))
        except StopIteration as done:
            self.pending = None
            self.body = done.value
            assert tuple(self.ast.nodes) == self.body and not self.ast.pending


def decode(tokens):
    cursor = Cursor()
    for token in tokens:
        cursor.append(token)
    if cursor.body is None:
        raise ValueError("Incomplete plan")
    parse(cursor.body, "block", MAX_BODY)
    return cursor.body


def render(tokens):
    cursor = Cursor()
    names = []
    for token in tokens:
        role, _ = cursor.pending
        if role == "number" and token in (ENTRY, UPDATED):
            names.append("READ_ENTRY" if token == ENTRY else "READ_UPDATED")
        else:
            names.append(token.name)
        cursor.append(token)
    return " ".join(names)
