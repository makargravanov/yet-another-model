"""Generate role-centered text from visible Python AST plus an edit label."""
import ast
from collections import defaultdict
from functools import lru_cache

from broad_edit.prepare import COMPARISONS, positions, rules, update_ast


def span(n):
    return (n.lineno,n.col_offset),(n.end_lineno,n.end_col_offset)


def byte_pos(lines, pos):
    row, col = pos
    return row, len(lines[row-1][:col].encode("utf-8"))


def contains(node, location):
    start,end=location
    return hasattr(node,"lineno") and span(node)[0] <= start <= end <= span(node)[1]


def names(node):
    return tuple(dict.fromkeys(n.id for n in ast.walk(node) if isinstance(n, ast.Name)))


def location(lines, edit, by_token, parents, tree):
    sites = by_token.get(edit.old, ())
    if len(sites) != 1:
        return None
    site = sites[0]
    where = byte_pos(lines, site.start), byte_pos(lines, site.end)
    nodes = [n for n in ast.walk(tree) if contains(n, where)]
    if edit.family in ("equality", "boundary"):
        choices = [n for n in nodes if isinstance(n, ast.Compare)
                   and any(type(op) is COMPARISONS[edit.old] for op in n.ops)]
        if len(choices) != 1:
            return None
        return names(choices[0]), "test"
    if edit.family in ("method", "builtin"):
        if edit.family == "method":
            choices = [n for n in nodes if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute) and n.func.attr == edit.old]
            if len(choices) != 1:
                return None
            return names(choices[0].func.value), "case operation"
        choices = [n for n in nodes if isinstance(n, ast.Call) and
                   isinstance(n.func, ast.Name) and n.func.id == edit.old]
        if len(choices) != 1:
            return None
        refs = tuple(dict.fromkeys(s for arg in choices[0].args for s in names(arg)))
        return refs, "selection"
    if edit.family == "number":
        choices = [n for n in nodes if isinstance(n, ast.Constant)
                   and type(n.value) is int and n.value == int(edit.old)]
        if len(choices) != 1 or isinstance(parents.get(choices[0]),ast.UnaryOp):
            return None
        parent = parents.get(choices[0])
        while parent is not None and not isinstance(parent,ast.FunctionDef):
            if isinstance(parent,ast.Assign):
                anchor=tuple(dict.fromkeys(s for t in parent.targets for s in names(t)))
                if anchor:
                    return anchor,"assignment"
            elif isinstance(parent,ast.AugAssign):
                anchor=names(parent.target)
                if anchor:
                    return anchor,"update"
            elif isinstance(parent,ast.Compare) and names(parent):
                return names(parent),"test"
            elif isinstance(parent,ast.Call):
                args=tuple(dict.fromkeys(s for a in parent.args for s in names(a)))
                if args:
                    return args,"call"
            elif isinstance(parent,(ast.BinOp,ast.Subscript)) and names(parent):
                return names(parent),"expression"
            parent=parents.get(parent)
    return None


WORDS = {str(n): k for n,k in enumerate(("zero","one","two","three","four","five","six"))}


def render(edit, tag, alternate=False):
    symbols, kind = tag
    refs = " and ".join(f"`{name}`" for name in symbols[:2])
    if not refs:
        return ""
    if edit.family == "boundary":
        include = edit.new.endswith("=")
        if alternate:
            verb = "belongs in" if include else "must be excluded from"
            return f"A value right on the boundary {verb} the {kind} involving {refs}."
        verb = "include the boundary case" if include else "exclude the boundary case"
        return f"For the {kind} involving {refs}, {verb}."
    if edit.family == "equality":
        mode = "equal" if edit.new == "==" else "different"
        if alternate:
            return f"In the {kind} with {refs}, exactly the cases where both sides are {mode} should be true."
        return f"Change the {kind} involving {refs} to pass when the values are {mode}."
    if edit.family == "builtin":
        which = "highest" if edit.new == "max" else "lowest"
        if alternate:
            return f"When selecting a value involving {refs}, let the {which} option win."
        return f"In the {kind} using {refs}, choose the {which} value."
    if edit.family == "method":
        case = "uppercase" if edit.new.endswith("upper") else "lowercase"
        if edit.new.startswith("is"):
            if alternate:
                return f"Accept {refs} when it is in {case} letters."
            return f"Make the case check on {refs} accept {case} text."
        if alternate:
            return f"Normalize {refs} using {case} letters."
        return f"Convert {refs} to {case} in the {kind}."
    num = WORDS[edit.new]
    if alternate:
        return f"The constant for the {kind} involving {refs} should now be {num}."
    return f"Set the literal in the {kind} involving {refs} to {num}."


@lru_cache(maxsize=16384)
def descriptions(source):
    tree = ast.parse(source)
    parents = {child:parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    by_token = positions(source)
    lines = source.splitlines()
    all_rules = defaultdict(list)
    for edit in rules():
        tag = location(lines, edit, by_token, parents, tree)
        if not tag:
            continue
        fixture = ast.parse(source)
        if not update_ast(fixture.body[0],edit):
            continue
        main = render(edit,tag)
        alt = render(edit,tag,True)
        if main and alt:
            all_rules[(main,alt)].append((edit.old,edit.new))
    return {options[0]: k for k,options in all_rules.items() if len(options) == 1}
