"""Rebuild tables from stored test logs without training or importing torch."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 83)
VARIANTS = ("original", "fixed", "adaptive", "free", "cap2", "force1", "force2", "force3")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(rows):
    assert len({(r["total"], r["groups"]) for r in rows}) == 1
    for row in rows:
        assert row["outcomes"].count("1") == row["correct"]
        assert len(row["outcomes"]) == row["total"]
    hits = [r["correct"] for r in rows]
    reads = {key: round(mean(r["reads"][key]["mean"] for r in rows), 4) for key in rows[0]["reads"]}
    return {
        "hits": hits,
        "total_per_seed": rows[0]["total"],
        "accuracy": round(100 * mean(hits) / rows[0]["total"], 3),
        "all_questions_correct": round(100 * mean(r["joint"] / r["groups"] for r in rows), 3),
        "reads": reads,
        "identifier_by_seed": [r["reads"]["identifier"]["mean"] for r in rows]
        if "identifier" in reads
        else None,
    }


def summary():
    data = {}
    for mode in VARIANTS:
        rows = [read(ROOT / "results" / f"{mode}-{s}.json") for s in SEEDS]
        out = {
            "tasks": {task: aggregate([row["tasks"][task] for row in rows]) for task in rows[0]["tasks"]}
        }
        if "prose" in rows[0]:
            meta = [read(ROOT / f"{mode}-{s}.json") for s in SEEDS]
            out["training_cpu"] = round(mean(m["history"][-1]["cpu"] for m in meta), 3)
            out["params"] = meta[0]["params"]
            chars = sum(row["prose"]["symbols"] for row in rows)
            totals = [sum(c) for c in zip(*(r["prose"]["reads"]["counts"] for r in rows), strict=True)]
            assert sum(totals) == chars
            out["prose"] = {
                "bpc": round(mean(row["prose"]["bpc"] for row in rows), 6),
                "reads": round(mean(row["prose"]["reads"]["mean"] for row in rows), 5),
                "depth_percent": [round(100 * n / chars, 4) for n in totals],
            }
        data[mode] = out
    return {"seeds": SEEDS, "models": data}


if __name__ == "__main__":
    s = summary()
    (ROOT / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    for name, stats in s["models"].items():
        print(name, stats.get("training_cpu"), stats.get("prose"))
        print({k: v["accuracy"] for k, v in stats["tasks"].items()})
