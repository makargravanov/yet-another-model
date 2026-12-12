"""Measure fixed legal-action ranking versus greedy for existing checkpoints."""
from argparse import ArgumentParser
import ast
from collections import Counter
import json
from pathlib import Path
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from architecture.common import encode_prompt, encode_source, fingerprint
from architecture.generate import greedy, load
from architecture.lex import EOS, PAD
from benchmark.evaluate import evaluate, read_jsonl
from broad_edit.prepare import positions, rules, update_ast
from broad_edit_action.actions import apply, build_action


def candidates(prompt):
    source = prompt.rsplit("\n# ", 1)[0]
    by_token = positions(source)
    raw_tree = ast.parse(source)
    result = []
    for edit in rules():
        if len(by_token.get(edit.old, ())) != 1:
            continue
        tree = ast.parse(source)
        if not update_ast(tree.body[0], edit):
            continue
        action = build_action(edit.old, edit.new)
        code = apply(prompt, action)
        if code and ast.dump(tree, include_attributes=False) == ast.dump(ast.parse(code), include_attributes=False):
            if ast.dump(raw_tree, include_attributes=False) == ast.dump(tree, include_attributes=False):
                raise ValueError("Edit should differ from visible source")
            result.append(action)
    return result


def repeat_batch(x, n):
    if isinstance(x, torch.Tensor):
        if len(x) != 1:
            raise ValueError("One encoded prompt per candidate batch")
        return x.expand(n, *x.shape[1:])
    if isinstance(x, tuple):
        return tuple(repeat_batch(y, n) for y in x)
    if isinstance(x, list):
        return [repeat_batch(y, n) for y in x]
    raise TypeError(type(x))


@torch.inference_mode()
def rank(model, vocab, prompt):
    actions = candidates(prompt)
    if not actions:
        return "", 0
    bindings = vocab.bindings(prompt)
    src = encode_source(vocab, prompt, bindings)[None]
    memory = repeat_batch(model.encode(src), len(actions))
    tgt = pad_sequence([encode_prompt(vocab, edit, bindings) for edit in actions],
                       batch_first=True, padding_value=PAD)
    logits, _ = model.decode(memory, tgt[:, :-1])
    logits[..., :EOS] = -torch.inf
    expected = tgt[:, 1:]
    logp = logits.log_softmax(-1).gather(2, expected.unsqueeze(2)).squeeze(2)
    scores = logp.masked_fill(expected == PAD, 0).sum(1)
    return actions[scores.argmax().item()], len(actions)


def greedy_action(model, vocab, source):
    bindings = vocab.bindings(source)
    src = encode_source(vocab, source, bindings)[None]
    return vocab.decode(greedy(model, src, 48)[0], bindings)


def same_site_pairs(task):
    groups = {}
    for uid, row in task.items():
        if row["family"] == "number":
            groups.setdefault((row["source"], row["old"]), []).append(uid)
    return [g for g in groups.values() if len(g) == 2
            and task[g[0]]["new"] != task[g[1]]["new"]]


def score(model, vocab, task):
    predictions = {"greedy": {}, "constrained": {}}
    seconds = Counter()
    histogram = Counter()
    for uid, row in task.items():
        prompt = row["prompt"]
        t0 = time.process_time()
        predictions["greedy"][uid] = greedy_action(model, vocab, prompt)
        seconds["greedy"] += time.process_time() - t0
        t0 = time.process_time()
        action, n = rank(model, vocab, prompt)
        seconds["constrained"] += time.process_time() - t0
        predictions["constrained"][uid] = action
        histogram[n] += 1
    pairs = same_site_pairs(task)
    result = {"n": len(task), "candidates": dict(sorted(histogram.items())), "numeric_pairs": len(pairs)}
    for mode, pred in predictions.items():
        programs = {uid: apply(task[uid]["prompt"], a) for uid, a in pred.items()}
        pass_ids = {uid for uid, r in task.items() if evaluate(programs[uid], r["cases"])["passed"]}
        result[mode] = dict(passed=len(pass_ids), compiled=sum(bool(p) for p in programs.values()),
                            both_numeric=sum(all(uid in pass_ids for uid in g) for g in pairs),
                            cpu_sec=round(seconds[mode], 4))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(17, 83), required=True)
    parser.add_argument("--arch", choices=("stencil", "rotary"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    suffix = f"{args.arch}-{args.seed}"
    paths = {
        "literal": Path("broad_edit/cache/val.jsonl"),
        "paraphrase": Path("broad_edit/cache/paraphrase.jsonl"),
        "semantic": Path("broad_edit_action/cache/semantic.jsonl"),
        "novel": Path("broad_edit_action/cache/semantic-mix/novel.jsonl"),
    }
    tasks = {mode: read_jsonl(p) for mode, p in paths.items()}
    for fold in tasks.values():
        if {r["split"] for r in fold.values()} != {"val"} or fold.keys() != tasks["literal"].keys():
            raise ValueError("Only the same edit development IDs are supported")
    output = {"seed": args.seed, "arch": args.arch,
              "inputs": {k: fingerprint(p) for k, p in paths.items()}, "variants": {}}
    for variant, name in (("original", suffix), ("mixed", f"{args.arch}-semantic-mix-{args.seed}")):
        path = Path("broad_edit_action/runs") / name / "last.pt"
        model, vocab, meta = load(path)
        if meta["step"] != 1800:
            raise ValueError("Require completed 1800-step model")
        warm = next(iter(tasks["literal"].values()))["prompt"]
        greedy_action(model, vocab, warm)
        rank(model, vocab, warm)
        output["variants"][variant] = {"checkpoint_sha256": fingerprint(path), "outcomes": {
            name: score(model, vocab, fold) for name, fold in tasks.items()
        }}
    args.out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
