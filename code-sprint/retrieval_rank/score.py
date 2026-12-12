"""Audit already frozen choices; evaluation cases never enter a ranking feature."""
import ast
from collections import Counter
import json

from benchmark.evaluate import evaluate, read_jsonl
from benchmark.natural_exclude import body_hash, prompt_hash
from natural_mix.retrieval import retrieval
from .dev import checked, DEV, SCORERS, WIDTHS
from .features import Prompt
from .index import CACHE, HERE, K, digest, training
from .selector import pick


def body(row):
    return body_hash(ast.parse(row["code"]).body[0])


def prompt_hashes(row):
    value = row["prompt"]
    return {prompt_hash(value), prompt_hash(value.partition("\n")[2])}


def audit(train, tasks):
    if train.keys() & tasks.keys():
        raise ValueError("Overlapping train/development IDs")
    train_body = {body(row) for row in train.values()}
    prompts = set().union(*(prompt_hashes(row) for row in train.values()))
    if train_body & {body(t) for t in tasks.values()}:
        raise ValueError("Normalized reference implementation overlap")
    if any(prompt_hashes(t) & prompts for t in tasks.values()):
        raise ValueError("Normalized prompt overlap")
    return dict(id_overlap=0, normalized_prompt_overlap=0, normalized_body_overlap=0)


def verify_baseline(train, tasks, choices):
    if tasks.keys() != choices.keys():
        raise ValueError("Missing or extra choices")
    prompts = [dict(id=i, prompt=t["prompt"]) for i,t in tasks.items()]
    baseline = retrieval(list(train.values()), prompts)
    for uid, row in choices.items():
        expected = [(i, s) for s,i,_ in baseline[uid][:K]]
        if [(c["id"], c["tfidf"]) for c in row["scores"]] != expected:
            raise ValueError("Different TF-IDF candidates, order or tie-breaking")
        for method in SCORERS:
            for k in WIDTHS:
                if row["picks"][f"{method}_{k}"] != pick(row["scores"],method,k):
                    raise ValueError("The chosen index did not match frozen scores")


def tally(rows, method):
    def winner(record):
        return record["indices"][method]

    def passed(record):
        i = winner(record)
        return bool(i is not None and record["pass_flags"][i])

    def old(record):
        return bool(record["pass_flags"] and record["pass_flags"][0])

    return dict(passed=sum(passed(r) for r in rows),
                changed=sum(winner(r) is not None and winner(r) != 0 for r in rows),
                gained=sum(passed(r) and not old(r) for r in rows),
                lost=sum(old(r) and not passed(r) for r in rows),
                both=sum(old(r) and passed(r) for r in rows),
                parameter_names_match=sum(winner(r) is not None and r["names"][winner(r)] for r in rows),
                passing_and_names_match=sum(passed(r) and r["names"][winner(r)] for r in rows),
                rank_histogram=dict(sorted(Counter((winner(r)+1) if winner(r) is not None else 0
                                                   for r in rows).items())))


def evaluate_frozen(train, name, metadata, folder=CACHE):
    tasks = checked(name)
    collision = audit(train, tasks)
    path = folder / f"choices-{name}.jsonl"
    if digest(path) != metadata["choice_sha256"] or metadata["input_sha256"] != DEV[name][2]:
        raise ValueError("Choices or data changed before evaluation")
    choices = read_jsonl(path)
    verify_baseline(train, tasks, choices)
    records = []
    for uid, task in tasks.items():
        candidate_ids = [r["id"] for r in choices[uid]["scores"]]
        programs = [train[i]["code"] for i in candidate_ids]
        scores = [evaluate(code, task["cases"], task.get("entry_point", "solve")) for code in programs]
        args = Prompt(task["prompt"]).args
        names = [tuple(a.arg for a in ast.parse(code).body[0].args.args) == args for code in programs]
        indices = dict(tfidf=0 if programs else None, **choices[uid]["picks"])
        records.append(dict(id=uid, candidates=candidate_ids, indices=indices, names=names,
                            pass_flags=[s["passed"] for s in scores], statuses=[s["status"] for s in scores]))
    details = folder / f"results-{name}.jsonl"
    details.write_text("".join(json.dumps(item)+"\n" for item in records))
    methods = {method:tally(records, method) for method in records[0]["indices"]}
    oracle = {k:sum(any(r["pass_flags"][:k]) for r in records) for k in WIDTHS}
    ref = json.loads((HERE.parent/"broad_mix"/f"broad-filtered-{name}-retrieval.json").read_text())
    if methods["tfidf"]["passed"] != ref["passed"] or oracle[5] != ref["oracle_top5"]:
        raise ValueError("The unchanged baseline or diagnostic failed reproduction")
    return dict(n=len(tasks), collision=collision, same_top_10_as_reference=True,
                missing=sum(not r["candidates"] for r in records), methods=methods, oracle_at_k=oracle,
                choices_sha256=digest(path), results_sha256=digest(details))


def main(folder=CACHE):
    train = training()
    picks = json.loads((folder/"choices.json").read_text())
    if picks["checkpoint_sha256"] != digest(folder/"rank.pt") or picks["plan_sha256"] != digest(HERE/"PLAN.md"):
        raise ValueError("Frozen experiment changed")
    result = {name:evaluate_frozen(train,name,picks["inputs"][name],folder) for name in DEV}
    rendered = json.dumps(result, indent=2) + "\n"
    (folder / "scores.json").write_text(rendered)
    for name, summary in result.items():
        print(name, {k:v["passed"] for k,v in summary["methods"].items()}, summary["oracle_at_k"])


if __name__ == "__main__":
    main()

