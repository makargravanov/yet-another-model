"""Aggregate training and development diagnostics. No examples, code or weights are exported."""
import json
from statistics import mean

from benchmark.evaluate import read_jsonl
from .index import CACHE, HERE, TRAIN_SHA, digest


def read(folder, stem):
    return json.loads((folder / f"{stem}.json").read_text())


def consistency(records):
    """These seeds use the same examples. Count shared changes, not independent samples."""
    reference = records[0]
    baseline = {uid for uid,r in reference.items() if r["pass_flags"] and r["pass_flags"][0]}
    decisions, passes = [], []
    for rows in records:
        if rows.keys() != reference.keys() or any(
            rows[i][key] != reference[i][key] for i in rows for key in ("candidates", "pass_flags")
        ):
            raise ValueError("Runs have different pools or guarded verdicts")
        picked = {uid:r["indices"]["calibrated_10"] for uid,r in rows.items()}
        decisions.append(picked)
        passes.append({u for u,k in picked.items() if k is not None and rows[u]["pass_flags"][k]})
    common, possible = set.intersection(*passes), set.union(*passes)
    return dict(n=len(reference), tfidf=len(baseline), mean_passed=mean(map(len, passes)),
                same_selected_id=sum(len({d[i] for d in decisions}) == 1 for i in reference),
                passed_all=len(common), gained_all=len(common-baseline),
                lost_all=len(baseline-possible), gained_any=len(possible-baseline),
                lost_any=len(baseline-common))


def summary():
    mine = read(CACHE,"mine")
    if mine["pairs_sha256"] != digest(CACHE/"pairs.jsonl") or mine["train_sha256"] != TRAIN_SHA:
        raise ValueError("Input or train-only labels changed")
    result = dict(plan_sha256=digest(HERE/"PLAN.md"), repeat_sha256=digest(HERE/"REPEAT.md"),
                  primary="calibrated_10", mining=mine, runs={})
    records = {"broad":[], "mbpp":[]}
    for seed in (17,83,137):
        folder = CACHE if seed == 17 else CACHE/f"seed-{seed}"
        fit, choices, scores = (read(folder,key) for key in ("fit","choices","scores"))
        if (fit["seed"] != seed or fit["train_sha256"] != TRAIN_SHA
                or fit["pairs_sha256"] != mine["pairs_sha256"]
                or choices["plan_sha256"] != result["plan_sha256"]
                or not digest(folder/"rank.pt") == fit["checkpoint_sha256"] == choices["checkpoint_sha256"]):
            raise ValueError("Fit, choices and plan are not paired")
        # Individual coefficient values belong to the local fit, not the public report.
        run = {key:value for key,value in fit.items() if key not in ("rank","lexical")}
        run["index_and_load_cpu_sec"] = choices["index_and_load_cpu_sec"]
        result["runs"][seed] = run
        for name, bucket in records.items():
            body, timing = scores[name], choices["inputs"][name]
            raw = folder / f"results-{name}.jsonl"
            if (digest(raw) != body["results_sha256"] or
                    not digest(folder/f"choices-{name}.jsonl") == timing["choice_sha256"] == body["choices_sha256"]):
                raise ValueError("Saved evaluation records changed")
            bucket.append(read_jsonl(raw))
            for method in body["methods"].values():
                method.pop("rank_histogram")
            body["input_sha256"] = timing["input_sha256"]
            body["mean_cpu_ms"] = {key:timing[key]["mean_ms"] for key in ("retrieval","reranking","total")}
            run[name] = body
    result["paired"] = {name:consistency(bucket) for name,bucket in records.items()}
    return result


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))

