"""Separate diagnostic controls over the same edit IDs. Never used by training."""
import re

from .prepare import positions

INSTRUCTION = re.compile(
    r"(?:Replace|Change) (?:the )?(?:operator|integer|builtin|method) "
    r"(\S+) (?:with|to) (\S+)\."
)


def literal_baseline(prompt):
    """Format-specific sanity check: read the old/new token from English text."""
    code, request = prompt.rsplit("\n# ", 1)
    match = INSTRUCTION.search(request)
    if not match:
        return None
    old, new = match.groups()
    sites = positions(code).get(old, [])
    if len(sites) != 1:
        return None
    site = sites[0]
    lines = code.splitlines(keepends=True)
    i = site.start[0] - 1
    lines[i] = lines[i][:site.start[1]] + new + lines[i][site.end[1]:]
    return "".join(lines)


def semantic_request(row):
    """Keep the original site, but describe the requested operation rather than spelling it."""
    old, new, kind = row["old"], row["new"], row["family"]
    if kind == "number":
        amount = {1: "one", 2: "two"}[int(new) - int(old)]
        return f"Increase the integer literal {old} by {amount}."
    if kind == "boundary":
        rule = "inclusive" if new.endswith("=") else "strict"
        return f"Make the {old} comparison {rule}."
    if kind == "equality":
        check = {"==": "equality", "!=": "inequality"}[new]
        return f"Change the {old} comparison to test for {check}."
    if kind == "builtin":
        which = {"min": "smallest", "max": "largest"}[new]
        return f"Change the {old} call to select the {which} value."
    if kind == "method":
        case = "uppercase" if new.endswith("upper") else "lowercase"
        effect = "test for" if new.startswith("is") else "convert to"
        return f"Change the {old} method to {effect} {case}."
    raise ValueError(f"Unknown kind: {kind}")


def semantic_variant(tasks):
    result = {}
    for uid, row in tasks.items():
        instruction = semantic_request(row) + " Return the full function."
        result[uid] = dict(row, prompt=row["original"] + "\n# " + instruction)
    return result
