"""Summarize paired dev scores and a prompt-only factorized inference control."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re

from benchmark.evaluate import evaluate, read_jsonl
from compound_edits.decode import decode
from compound_edits.prepare import records, render

LITERAL = re.compile(r"Change (\S+) to (\S+) at its unique token\.")


def literal_actions(prompt):
    request = prompt.rsplit("\n# ", 1)[1]
    matches = LITERAL.findall(request)
    return "\n".join(f"PATCH {old} TO {new}" for old, new in matches)


def counts(tasks, actions):
    statuses = Counter()
    compiled = 0
    for uid, row in tasks.items():
        code = decode(row["prompt"], actions[uid])
        compiled += bool(code)
        statuses[evaluate(code, row["cases"])["status"]] += 1
    return dict(passed=statuses["pass"], compiled=compiled, statuses=statuses)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("compound_edits/validation.json"))
    args = parser.parse_args()
    task_root = Path("compound_edits")
    dev = {r["id"]: (r, a, b) for r, a, b in records(Path("broad_edit/cache/val.jsonl"), "val")}
    tasks = {k: read_jsonl(task_root / "cache" / (k + ".jsonl"))
             for k in ("literal", "reversed", "semantic")}
    if not tasks["literal"].keys() == tasks["reversed"].keys() == tasks["semantic"].keys():
        raise ValueError("Mismatched development edit IDs")
    for mode, data in tasks.items():
        for uid, row in data.items():
            if row["split"] != "val" or row["prompt"] != render(*dev[uid], mode)["prompt"]:
                raise ValueError("Non-matching development prompt")
    k = len(tasks["semantic"])
    result = dict(n=k, joint={}, explicit_rule={}, independent_actions={})
    for mode in ("literal", "reversed"):
        row = tasks[mode]
        result["explicit_rule"][mode] = counts(row, {u: literal_actions(r["prompt"]) for u, r in row.items()})
    for kind in ("stencil", "rotary"):
        root = task_root / "runs" / (kind + "-17")
        events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
        end = next(row for row in reversed(events) if row.get("step") == 1200 and row["event"] == "train")
        result["joint"][kind] = dict(train_cpu_sec=end["train_cpu_sec"], source_tokens=end["source_tokens"],
                                     target_tokens=end["target_tokens"], outcomes={})
        for mode, row in tasks.items():
            p = read_jsonl(root / (mode + "-actions.jsonl"))
            if p.keys() != row.keys():
                raise ValueError("Non-matching predictions")
            result["joint"][kind]["outcomes"][mode] = counts(row, {uid: x["code"] for uid, x in p.items()})
        single_root = Path("broad_edit_action/runs") / (kind + "-semantic-mix-17")
        # Score the already-generated single-request outputs atomically. The two
        # input clauses are visible; no correct edit action or tests guide decoding.
        result["independent_actions"][kind] = {}
        for variant in ("original", "mixed"):
            for style in ("semantic", "novel"):
                one = read_jsonl(single_root / (variant + "-" + style + "-actions.jsonl"))
                pred = {}
                for uid in tasks["semantic"]:
                    _, a, b = dev[uid]
                    pred[uid] = one[a["id"]]["code"].strip() + "\n" + one[b["id"]]["code"].strip()
                result["independent_actions"][kind][variant + "_training_" + style] = counts(tasks["semantic"], pred)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
