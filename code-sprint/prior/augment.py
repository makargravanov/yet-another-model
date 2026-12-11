"""Training-only literal transfer for this synthetic integer/list corpus.

A positive scalar in both prompt and Python can be varied in lockstep. Do
not reuse old test cases after changing a constant. This is a supervised
prompt/body augmentation, not a way to generate a solver or test data.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from time import process_time

# Match isolated integers, not variable names, decimals or scientific notation.
INTEGER = re.compile(r"(?<![\w.])\d+(?!\w|\.\d)")


def scalar_args(tree):
    """Whitelist positive scalar operands, excluding signs and slice indices."""
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
        ):
            children = (node.left, node.right)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in ("min", "max")):
            children = node.args
        elif isinstance(node, ast.Compare) and all(isinstance(op, ast.Gt) for op in node.ops):
            children = node.comparators
        else:
            continue
        for child in children:
            if isinstance(child, ast.Constant) and type(child.value) is int and 1 <= child.value <= 9:
                yield str(child.value)


def candidates(prompt, code):
    source, target = Counter(INTEGER.findall(prompt)), Counter(INTEGER.findall(code))
    return sorted({n for n in scalar_args(ast.parse(code)) if source[n] == target[n] == 1})


def replace(text, old, new):
    return INTEGER.sub(lambda m: new if m.group() == old else m.group(), text)


def draw_literal(rng):
    # No training examples with a two-digit literal. Also avoid embedding a
    # substring 10..19 in the new integer, even though digits tokenize singly.
    return rng.choice("2345678") + rng.choice("023456789") + rng.choice("0123456789")


def augment(rows, seed=9087):
    """Change one numeral in a deterministic quarter of the original rows."""
    rng = random.Random(seed)
    options = {}
    for i, row in enumerate(rows):
        if row.get("split") != "train":
            raise ValueError("use only the generated training split")
        choices = candidates(row["prompt"], row["code"])
        if choices:
            options[i] = choices
    count = len(rows) // 4
    if len(options) < count:
        raise ValueError(f"fewer than {count} unambiguous rows")
    selected = set(rng.sample(list(options), count))
    stats, used, transformed = Counter(), set(), []
    for i, row in enumerate(rows):
        prompt, code = row["prompt"], row["code"]
        if i in selected:
            old = rng.choice(options[i])
            new = draw_literal(rng)
            prompt, code = replace(prompt, old, new), replace(code, old, new)
            stats[row["family"]] += 1
        if prompt in used:
            raise ValueError("repeated prompt")
        used.add(prompt)
        transformed.append({"prompt": prompt, "code": code, "split": "train"})
    return transformed, dict(seed=seed, n=len(rows), eligible=len(options), changed=count,
                             changed_by_family=dict(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("benchmark/data/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("prior/data/scalars.jsonl"))
    parser.add_argument("--seed", type=int, default=9087)
    args = parser.parse_args()
    if args.train.resolve() == args.out.resolve():
        parser.error("keep the unmodified training file")
    t0 = process_time()
    raw = args.train.read_bytes()
    data, stats = augment([json.loads(s) for s in raw.splitlines() if s.strip()], args.seed)
    encoded = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(encoded)
    stats.update(source_sha256=hashlib.sha256(raw).hexdigest(),
                 train_sha256=hashlib.sha256(encoded).hexdigest(), cpu_s=process_time() - t0)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
