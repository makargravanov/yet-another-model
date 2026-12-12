"""Turn checked OCI train/dev references into an English single-edit task.

No original prose, test inputs, outputs, or operation labels go into the
neural input. Each prompt contains original code and one English request.
"""
import ast
from collections import Counter
import copy
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import tokenize

from benchmark.evaluate import evaluate, same_value
from benchmark.guard import Interpreter, Rejected, prepare
from broad_mix.prepare import group_key

CACHE = Path("broad_edit/cache")
TRAIN = Path("benchmark/cache/oci_extended/broad-filtered.jsonl")
DEV = Path("broad_mix/cache/broad-val.jsonl")
PINS = {
    TRAIN: "ba5f26861af6592075e8137a5d9ca25e18b8561ed68b5a972b9a6be6e1da18ed",
    DEV: "ae12fbbb3fc30063f9ec77c0c67354024d6cdc53c25441db55a207774a22209f",
}
COMPARISONS = {"<": ast.Lt, "<=": ast.LtE, ">": ast.Gt, ">=": ast.GtE,
               "==": ast.Eq, "!=": ast.NotEq}
PAIRS = [("boundary", "<", "<="), ("boundary", ">", ">="),
         ("equality", "==", "!="), ("builtin", "min", "max"),
         ("method", "lower", "upper"), ("method", "islower", "isupper")]
REQUESTS = (
    "Replace the {kind} {old} with {new}. Return the full function.",
    "Change {kind} {old} to {new}. Return the full function.",
)
PARAPHRASE = "Return the full function. Change the {kind} {old} to {new}."
KINDS = dict(boundary="operator", equality="operator", builtin="builtin",
             method="method", number="integer")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_sources(path, split):
    raw = path.read_bytes()
    if digest(raw) != PINS[path]:
        raise ValueError(f"{path}: unexpected input fingerprint")
    sources = {}
    for line in raw.splitlines():
        # The expanded train artifact also contains MBPP rows. Exclude them
        # at the ID boundary, before obtaining any code or case records.
        if not line.startswith((b'{"id": "oci/', b'{"id":"oci/')):
            continue
        row = json.loads(line)
        if (row["split"] != split or not row["family"].startswith("oci_")
                or row["id"] in sources or row["entry_point"] != "solve"):
            raise ValueError(f"{path}: invalid OCI source {row['id']}")
        sources[row["id"]] = row
    if len(sources) != (2646 if split == "train" else 128):
        raise ValueError("unexpected OCI source count")
    return sources


@dataclass(frozen=True)
class Edit:
    family: str
    old: str
    new: str

    def request(self, template):
        return template.format(kind=KINDS[self.family], old=self.old, new=self.new)


def rules():
    for family, a, b in PAIRS:
        yield Edit(family, a, b)
        yield Edit(family, b, a)
    # Two distinct replacement values make selecting the right request
    # nontrivial even when the source has only one editable literal.
    for i in range(5):
        for delta in (1, 2):
            yield Edit("number", str(i), str(i + delta))


def positions(code):
    found = {}
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type in (tokenize.NUMBER, tokenize.OP, tokenize.NAME):
            found.setdefault(token.string, []).append(token)
    return found


def update_ast(fn, edit):
    """Apply one approved AST change, independently of the text replacement."""
    old, new = edit.old, edit.new
    if edit.family == "number":
        if any(isinstance(n, ast.UnaryOp) and isinstance(n.operand, ast.Constant)
               and n.operand.value == int(old) for n in ast.walk(fn)):
            return False  # signed constants make instructions ambiguous
    changed = 0
    for node in ast.walk(fn):
        if edit.family == "number" and type(node) is ast.Constant:
            if type(node.value) is int and node.value == int(old):
                node.value = int(new)
                changed += 1
        elif edit.family in ("boundary", "equality") and type(node) is ast.Compare:
            for i, op in enumerate(node.ops):
                if type(op) is COMPARISONS[old]:
                    node.ops[i] = COMPARISONS[new]()
                    changed += 1
        elif type(node) is ast.Call:
            if edit.family == "builtin" and type(node.func) is ast.Name and node.func.id == old:
                node.func.id = new
                changed += 1
            if edit.family == "method" and type(node.func) is ast.Attribute and node.func.attr == old:
                node.func.attr = new
                changed += 1
    return changed == 1


def replace(code, where, edit):
    lines = code.splitlines(keepends=True)
    index, left = where.start
    before, after = lines[index - 1][:left], lines[index - 1][where.end[1]:]
    lines[index - 1] = before + edit.new + after
    return "".join(lines)


def checked(code, fn, at, edit, probes):
    expected = copy.deepcopy(fn)
    if not update_ast(expected, edit):
        return None
    target = replace(code, at, edit)
    try:
        changed = prepare(target)
        if ast.dump(expected) != ast.dump(changed):
            return None  # reject any unintended AST change
        cases = []
        differences = 0
        for probe in probes:
            actual = Interpreter(changed, probe["args"]).run()
            if not same_value(actual, json.loads(json.dumps(actual, allow_nan=False))):
                return None
            differences += not same_value(actual, probe["expected"])
            cases.append(dict(args=probe["args"], expected=actual))
    except (SyntaxError, Rejected, ArithmeticError, LookupError, TypeError, RecursionError, ValueError):
        return None
    if not differences or not evaluate(target, cases)["passed"]:
        return None
    return dict(code=target, cases=cases, changed_cases=differences)


def candidates(row):
    uid, code = row["id"], row["code"]
    fn = prepare(code)
    if not evaluate(code, row["cases"])["passed"]:
        raise ValueError(f"{uid}: original reference fails")
    available = positions(code)
    for edit in rules():
        sites = available.get(edit.old, ())
        if len(sites) != 1:
            continue
        change = checked(code, fn, sites[0], edit, row["cases"])
        if change:
            yield edit, change


def render(source, edit, change, template):
    instruction = edit.request(template)
    ident = digest((source["id"] + "/" + repr(edit)).encode())[:20]
    return dict(id=ident, source=source["id"], split=source["split"],
                family=edit.family, challenge=source["family"], old=edit.old, new=edit.new,
                original=source["code"], entry_point="solve",
                prompt=source["code"] + "\n# " + instruction, **change)


def distinct_options(row, exclude, stats):
    chosen = []
    for edit, change in candidates(row):
        if group_key(change["code"]) in exclude:
            stats["excluded_target_shapes"] += 1
            continue
        if any(all(same_value(a["expected"], b["expected"])
                   for a, b in zip(change["cases"], alt["cases"])) for _, alt in chosen):
            continue
        chosen.append((edit, change))
    # Prefer different operations; the same priority applies to both splits.
    chosen.sort(key=lambda c: (c[0].family == "number",
                              digest((row["id"] + repr(c[0])).encode())))
    return chosen[:2]


def generate(sources, exclude=frozenset()):
    rows, alternate = [], []
    stats = Counter()
    for uid, source in sources.items():
        if group_key(source["code"]) in exclude:
            stats["excluded_source_shapes"] += 1
            continue
        options = distinct_options(source, exclude, stats)
        stats[f"sources_with_{len(options)}_edits"] += 1
        template = REQUESTS[int(digest(uid.encode()), 16) % len(REQUESTS)]
        for edit, change in options:
            rows.append(render(source, edit, change, template))
            if source["split"] == "val":
                alternate.append(render(source, edit, change, PARAPHRASE))
    if len({r["id"] for r in rows}) != len(rows) or len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("duplicate IDs or edit requests")
    return rows, alternate, dict(stats)


def save(name, rows):
    raw = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows).encode()
    (CACHE / f"{name}.jsonl").write_bytes(raw)
    return dict(n=len(rows), sources=len({r["source"] for r in rows}), sha256=digest(raw),
                families=Counter(r["family"] for r in rows))


def main():
    train, dev = read_sources(TRAIN, "train"), read_sources(DEV, "val")
    if set(train) & set(dev):
        raise ValueError("source ID collision")
    for group in (lambda r: r["group_sha256"], lambda r: group_key(r["code"])):
        if {group(r) for r in train.values()} & {group(r) for r in dev.values()}:
            raise ValueError("source group collision")
    training, _, tstats = generate(train)
    shapes = {group_key(r[k]) for r in training for k in ("original", "code")}
    validation, paraphrases, vstats = generate(dev, shapes)
    if set(r["id"] for r in training) & set(r["id"] for r in validation):
        raise ValueError("edit ID collision")
    CACHE.mkdir(parents=True, exist_ok=True)
    report = dict(inputs={str(k): v for k, v in PINS.items()},
                  train=save("train", training), val=save("val", validation),
                  paraphrase=save("paraphrase", paraphrases),
                  train_stats=tstats, val_stats=vstats)
    (CACHE / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
