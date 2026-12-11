"""Free-running greedy evaluation. Generated source is never executed."""

import argparse
import ast
import json
from pathlib import Path

import torch

from corpus import evaluation
from run import batch, load


def signature(text):
    """Recognize the tiny expression language only for post-hoc behavioral scoring."""
    tree = ast.parse(text)
    (fn,) = tree.body
    if not isinstance(fn, ast.FunctionDef):
        raise TypeError
    (arg,) = fn.args.args
    (ret,) = fn.body
    if (
        fn.decorator_list
        or fn.returns
        or fn.args.defaults
        or fn.args.posonlyargs
        or fn.args.kwonlyargs
        or fn.args.vararg
        or fn.args.kwarg
        or arg.annotation
        or not isinstance(ret, ast.Return)
    ):
        raise ValueError

    def compute(expr, x):
        if isinstance(expr, ast.Name) and expr.id == arg.arg:
            return x
        if isinstance(expr, ast.Constant) and type(expr.value) is int and 0 <= expr.value <= 9:
            return expr.value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            return -compute(expr.operand, x)
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "abs"
            and not expr.keywords
            and len(expr.args) == 1
            and arg.arg != "abs"
        ):
            return abs(compute(expr.args[0], x))
        if isinstance(expr, ast.BinOp):
            a, b = compute(expr.left, x), compute(expr.right, x)
            if max(abs(a), abs(b)).bit_length() > 256:
                raise ValueError
            if isinstance(expr.op, ast.Add):
                return a + b
            if isinstance(expr.op, ast.Sub):
                return a - b
            if isinstance(expr.op, ast.Mult):
                return a * b
            if isinstance(expr.op, ast.FloorDiv) and b:
                return a // b
            if isinstance(expr.op, ast.Pow) and b == 2:
                return a**2
        raise ValueError

    return fn.name, arg.arg, tuple(compute(ret.value, i) for i in range(-16, 17))


def behavioral(answer, expected):
    try:
        return signature(answer) == signature(expected)
    except (TypeError, ValueError, SyntaxError):
        return False


def groups(rows, n=64):
    for i in range(0, len(rows), n):
        yield rows[i : i + n]


@torch.inference_mode()
def measure(model, codec, key, rows):
    predictions = []
    for group in groups(rows):
        x, y, _, _ = batch(codec, group)
        tokens = model.generate(*model.encode(x, y))
        for row, ids in zip(group, tokens.tolist()):
            pred = codec.decode(ids)
            expected = codec.encode(row.answer) + [codec.END]
            exact = ids[: len(expected)] == expected
            record = dict(**row.as_dict(), predicted=pred, exact=exact)
            if key.startswith("write"):
                record["behavior"] = behavioral(pred, row.answer)
            predictions.append(record)
    summary = {"n": len(rows), "exact": sum(p["exact"] for p in predictions)}
    if key.startswith("write"):
        summary["behavior"] = sum(p["behavior"] for p in predictions)
    if key.startswith("print"):
        summary["both"] = sum(
            a["exact"] and b["exact"] for a, b in zip(predictions[::2], predictions[1::2])
        )
        summary["same_answer"] = sum(
            a["predicted"] == b["predicted"] for a, b in zip(predictions[::2], predictions[1::2])
        )
    return summary, predictions


@torch.inference_mode()
def intervention(model, codec, rows, **options):
    exact = 0
    for group in groups(rows):
        x, y, prefix, labels = batch(codec, group)
        scores = model.decode(*model.encode(x, y, **options), prefix)
        exact += int((scores.argmax(-1).eq(labels) | labels.eq(0)).all(1).sum())
    return exact


def evaluate(path, data, dump=False):
    model, codec = load(path)
    summary, trace, controls = {}, {}, {}
    for key, rows in data.items():
        stats, preds = measure(model, codec, key, rows)
        summary[key] = stats
        # Independently confirm the faster exact-match metric used for ablations.
        assert stats["exact"] == intervention(model, codec, rows), (key, stats)
        print(path.stem, key, stats, flush=True)
        trace[key] = preds if dump else [preds[0]] + [x for x in preds if not x["exact"]][:1]
        if model.kind != "dense":
            if model.kind == "recurrent" and rows[0].late:
                controls.setdefault("no_table", {})[key] = intervention(
                    model, codec, rows, associative=False
                )
            for name, options in [
                ("uniform", {"routing": "uniform"}),
                ("forget", {"routing": "forget"}),
                ("one_step", {"steps": 1}),
                ("reset", {"reset": True}),
            ]:
                if name == "reset" and not rows[0].late:
                    continue
                controls.setdefault(name, {})[key] = intervention(model, codec, rows, **options)
    return {"test": summary, "ablations": controls, "examples": trace}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--all", action="store_true", help="retain every prediction")
    p.add_argument("--out", type=Path, default=Path("results.json"))
    args = p.parse_args()
    torch.set_num_threads(1)
    data = evaluation()
    results = {path.stem: evaluate(path, data, args.all) for path in args.paths}
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
