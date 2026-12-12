"""Translate between the original exact pipeline representation and a tiny DSL."""
import re

from benchmark.generate import FINISH, OPS


HEADER = "def solve(x):"
BIND = "    x = "
RETURN = "    return "
LINE = re.compile(r"[a-z]+(?: [1-9][0-9]?)?")


def encode(code, family):
    """Used to create training targets; never run on an inference request."""
    lines = code.splitlines()
    if lines[0] != HEADER or not lines[-1].startswith(RETURN):
        raise ValueError("Invalid reference header")
    operations = []
    for line in lines[1:-1]:
        if not line.startswith(BIND):
            raise ValueError("Invalid reference assignment")
        rhs = line[len(BIND):]
        hits = []
        for name, op in OPS[family].items():
            args = range(op.lo, 20) if op.lo else (None,)
            for k in args:
                if rhs == op.code.format(k):
                    hits.append(f"{name} {k}" if k is not None else name)
        if len(hits) != 1:
            raise ValueError(f"{family}: no unique operation for {rhs}")
        operations.extend(hits)
    finals = [name for name, finish in FINISH.items() if lines[-1] == RETURN + finish.code]
    if len(finals) != 1:
        raise ValueError("Invalid reference return")
    return f"{family}: " + ", ".join(operations) + f"; {finals[0]}\n"


def decode(text):
    """Return no code on malformed plans. Neither prompt nor tests are needed."""
    if len(text) > 512:
        return ""
    family, colon, body = text.strip().partition(":")
    actions, semi, finish = body.partition(";")
    finish = finish.strip()
    if not (colon and semi and family in OPS and finish in FINISH):
        return ""
    if family == "integer" and finish != "result":
        return ""
    parts = [x.strip() for x in actions.split(",")]
    if not 2 <= len(parts) <= 6:
        return ""
    lines = [HEADER]
    for part in parts:
        if not LINE.fullmatch(part):
            return ""
        name, _, argument = part.partition(" ")
        op = OPS[family].get(name)
        if op is None or bool(op.lo) != bool(argument):
            return ""
        k = int(argument) if argument else None
        if k is not None and not op.lo <= k <= 19:
            return ""
        lines.append(BIND + op.code.format(k))
    lines.append(RETURN + FINISH[finish].code)
    return "\n".join(lines)
