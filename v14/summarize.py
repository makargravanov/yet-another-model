"""Combine paired trials from their raw JSON logs, checking all denominators."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 83)


def read(label):
    return json.loads((ROOT / "results" / f"{label}.json").read_text(encoding="utf-8"))


def reduce_scores(scores):
    counts = [s["correct"] for s in scores]
    totals = {s["total"] for s in scores}
    assert len(totals) == 1
    total = totals.pop()
    return {
        "by_seed": counts,
        "per_seed": total,
        "percent": round(100 * mean(counts) / total, 3),
        "all_in_group_percent": round(100 * mean(s["all_correct"] / s["groups"] for s in scores), 3),
    }


def summarize():
    summary = {"seeds": SEEDS, "stages": {}, "interventions": {}}
    for stage in ("mixed", "fixed", "varied", "balanced"):
        section = {}
        for version in ("v13", "v14"):
            labels = [f"{version}-{stage}-{seed}" for seed in SEEDS]
            rows = [read(label) for label in labels]
            values = {task: reduce_scores([r["full"][task] for r in rows]) for task in rows[0]["full"]}
            out = {"accuracy": values}
            if "books" in rows[0]:
                out["bpc"] = round(mean(r["books"]["all"]["bpc"] for r in rows), 6)
                pairs = [read(label + ".pairs") for label in labels]
                out["pairs"] = [
                    {"operations": a["operations"], **reduce_scores([a, b])}
                    for a, b in zip(*pairs, strict=True)
                ]
                out["all_pairs"] = reduce_scores(
                    [
                        {
                            key: sum(r[key] for r in pair)
                            for key in ("correct", "total", "groups", "all_correct")
                        }
                        for pair in pairs
                    ]
                )
                if version == "v14":
                    for record, results in zip(rows, pairs, strict=True):
                        held = [e for group in results for e in group["outputs"] if e["v13_test_subset"]]
                        assert len(held) == 65
                        assert sum(e["exact"] for e in held) == record["full"]["write_novel"]["correct"]
            section[version] = out
        summary["stages"][stage] = section
    ablations = [read(f"gates-{s}") for s in SEEDS]
    for mode in ablations[0]:
        summary["interventions"][mode] = {
            task: reduce_scores([r[mode][task] for r in ablations]) for task in ablations[0][mode]
        }
    for task, result in summary["interventions"]["full"].items():
        assert result == summary["stages"]["balanced"]["v14"]["accuracy"][task]
    return summary


if __name__ == "__main__":
    stats = summarize()
    (ROOT / "summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for name, stage in stats["stages"].items():
        for version, values in stage.items():
            print(
                name,
                version,
                "bpc",
                values.get("bpc"),
                "all pairs",
                values.get("all_pairs", {}).get("percent"),
            )
            print({k: v["percent"] for k, v in values["accuracy"].items()})
    for mode, tasks in stats["interventions"].items():
        print(mode, {k: v["percent"] for k, v in tasks.items()})
