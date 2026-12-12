"""Aggregate the two fixed seeds from recorded logs. Uses only Python's standard library."""

import json
from pathlib import Path
from statistics import mean

KINDS = ("graph", "gru", "transformer")
SEEDS = (17, 83)


def read(path):
    return json.loads(Path(path + ".json").read_text(encoding="utf-8"))


def avg(values):
    return round(mean(values), 6)


def ratios(runs):
    out = {}
    for task in runs[0]:
        rows = [r[task] for r in runs]
        assert len({r["total"] for r in rows}) == 1
        score = {
            "correct_by_seed": [r["correct"] for r in rows],
            "total_per_seed": rows[0]["total"],
            "accuracy": avg(r["correct"] / r["total"] for r in rows),
        }
        if "groups" in rows[0]:
            score["all_questions_correct"] = avg(r["all_correct"] / r["groups"] for r in rows)
        out[task] = score
    return out


def language(paths, mode="test", words=False):
    runs = [read(p + ".eval")[mode] for p in paths]
    result = {
        book: {metric: avg(r[book][metric] for r in runs) for metric in ("bpc", "accuracy")}
        for book in runs[0]
    }
    if words:
        result["words"] = ratios([read(p + ".words") for p in paths])
    return result


def summarize():
    stress = read("stress")
    out = {"seeds": SEEDS, "literature": {}, "mixed": {}, "stress": {}, "spacing": {}}
    for kind in KINDS:
        paths = [f"{kind}-{s}" for s in SEEDS]
        runs = [read(p) for p in paths]
        out["literature"][kind] = dict(
            params=runs[0]["params"],
            cpu_seconds=avg(r["history"][-1]["cpu"] for r in runs),
            **language(paths, words=True),
        )
        mixed = ["mixed-" + p for p in paths]
        out["mixed"][kind] = {
            "literature": language(mixed),
            "tasks": ratios([read(p + ".tasks")["full"] for p in mixed]),
        }
        out["stress"][kind] = ratios([stress[p] for p in mixed])
        if kind == "graph":
            out["literature"]["cut_edges"] = language(paths, "cut_edges")
            out["mixed"]["cut_edges"] = {
                "literature": language(mixed, "cut_edges"),
                "tasks": ratios([read(p + ".tasks")["cut_edges"] for p in mixed]),
            }
    for variant in ("fixed", "varied"):
        out["spacing"][variant] = ratios([read(f"spacing/{variant}-{s}")["test"] for s in SEEDS])
    return out


if __name__ == "__main__":
    summary = summarize()
    Path("summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for kind, stats in summary["literature"].items():
        print(
            kind,
            stats["all"],
            stats.get("cpu_seconds"),
            {k: v["accuracy"] for k, v in stats.get("words", {}).items()},
        )
    for section in ("mixed", "stress", "spacing"):
        print(section)
        for kind, scores in summary[section].items():
            if section == "mixed":
                print(kind, scores["literature"]["all"])
            print(
                kind, {k: round(100 * v["accuracy"], 2) for k, v in scores.get("tasks", scores).items()}
            )
