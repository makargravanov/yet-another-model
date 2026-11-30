"""Generate typed AST neighbors from the training catalog only."""

from grammar import MAX_BODY, RULES, Node, Prefix
from editor import sites


def substitutions(tokens, kind):
    for site in sites(tokens, kind):
        old = tokens[site.start]
        children = RULES[site.kind][old]
        cursor = Prefix(site.kind, site.end - site.start, scope=site.scope, depth=site.depth)
        for token in cursor.allowed():
            if token != old and RULES[site.kind][token] == children:
                yield (*tokens[:site.start], token, *tokens[site.start + 1:])


def swaps(tokens):
    layout = sites(tokens)
    for site in layout:
        if tokens[site.start] != Node.SEQ:
            continue
        first, rest = site.children
        if tokens[rest] != Node.SEQ:
            continue
        second, tail = layout[rest].children
        candidate = (
            *tokens[:site.start], Node.SEQ, *tokens[second:tail],
            Node.SEQ, *tokens[first:rest], *tokens[tail:],
        )
        cursor = Prefix("block", MAX_BODY)
        try:
            for item in candidate:
                cursor.append(item)
        except ValueError:
            continue
        if not cursor.pending:
            yield candidate


def library(programs):
    seeds = dict.fromkeys(program.tree for program in programs)
    expanded = dict(seeds)
    for body, result in seeds:
        for neighbor in substitutions(body, "block"):
            expanded[(neighbor, result)] = None
        for neighbor in substitutions(result, "number"):
            expanded[(body, neighbor)] = None
        for neighbor in swaps(body):
            expanded[(neighbor, result)] = None
    return tuple(seeds), tuple(expanded)
