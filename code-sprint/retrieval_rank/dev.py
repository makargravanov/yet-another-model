"""Development-only pinned files. There is deliberately no split selector."""
import json
from pathlib import Path
from statistics import median
from time import process_time

import torch

from benchmark.evaluate import read_jsonl
from .index import CACHE, HERE, LAB, K, digest
from .selector import Selector, pick

DEV = {
    "broad": (LAB / "broad_mix/cache/broad-val.jsonl", 128,
              "ae12fbbb3fc30063f9ec77c0c67354024d6cdc53c25441db55a207774a22209f"),
    "mbpp": (LAB / "benchmark/cache/mbpp/val.jsonl", 16,
             "8b50923854874caa033af8719807ff623c2e0f908010f89611f104356f9acb04"),
}
SCORERS = ("calibrated", "lexical", "compatibility")
WIDTHS = (10, 5)


def checked(name):
    path, n, sha = DEV[name]
    if digest(path) != sha:
        raise ValueError(f"{name} development data mismatch")
    records = read_jsonl(path)
    if len(records) != n or any(r["split"] != "val" for r in records.values()):
        raise ValueError("Unexpected validation partition")
    return records


def choose_inputs(selector, prompts):
    timing, choices = [], []
    for uid, text in prompts.items():
        scores, seconds = selector.rank(text)
        picks = {f"{method}_{k}":pick(scores, method, k) for method in SCORERS for k in WIDTHS}
        choices.append(dict(id=uid, scores=scores, picks=picks))
        timing.append(seconds)
    return choices, timing


def timings(samples):
    return dict(total_sec=round(sum(samples), 6), mean_ms=round(1000*sum(samples)/len(samples), 4),
                median_ms=round(1000*median(samples), 4))


def main(seed=17, folder=CACHE):
    torch.set_num_threads(1)
    checkpoint = folder / "rank.pt"
    before = json.loads((folder/"fit.json").read_text())
    if not (digest(checkpoint) == before["checkpoint_sha256"] and before["seed"] == seed):
        raise ValueError("Use the matching fit")
    began = process_time()
    selector = Selector.load(checkpoint)
    report = dict(index_and_load_cpu_sec=round(process_time()-began, 6),
                  checkpoint_sha256=digest(checkpoint), plan_sha256=digest(HERE/"PLAN.md"), inputs={})
    for name in DEV:
        prompts = {uid:r["prompt"] for uid,r in checked(name).items()}
        if selector.examples.keys() & prompts.keys():
            raise ValueError("Train and evaluation IDs intersect")
        choices, timing = choose_inputs(selector, prompts)
        path = folder / f"choices-{name}.jsonl"
        path.write_text("".join(json.dumps(item, allow_nan=False)+"\n" for item in choices))
        report["inputs"][name] = dict(input_sha256=DEV[name][2], choice_sha256=digest(path),
                                      retrieval=timings([r for r,_ in timing]),
                                      reranking=timings([c for _,c in timing]),
                                      total=timings([r+c for r,c in timing]))
    rendered = json.dumps(report,indent=2) + "\n"
    (folder / "choices.json").write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()

