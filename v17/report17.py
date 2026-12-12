"""Combine independently recorded outcomes; no torch or corpus required."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 83)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def logs(mode="guided", suffix=""):
    return [read(ROOT / "results" / f"{mode}-{s}{suffix}.json") for s in SEEDS]


def pair(rows):
    n = sum(r["n"] for r in rows)
    hits = [r["hits"] for r in rows]
    joint = sum(r["joint"] for r in rows)
    groups = sum(r["groups"] for r in rows)
    assert all(r["outcomes"].count("1") == r["hits"] and len(r["outcomes"]) == r["n"] for r in rows)
    out = {
        "seeds": hits,
        "hits": sum(hits),
        "n": n,
        "percent": round(sum(hits) * 100 / n, 3),
        "joint": joint,
        "groups": groups,
    }
    if "mean_steps" in rows[0]:
        out["steps"] = round(mean(r["mean_steps"] for r in rows), 4)
        out["capped"] = sum(r["capped"] for r in rows)
    return out


def main():
    guided = logs()
    all_stats = {"seeds": SEEDS}
    for mode in ("answer", "short", "warm", "guided"):
        runs = logs(mode)
        report = {
            group: {k: pair([r[group][k] for r in runs]) for k in data}
            for group, data in runs[0].items()
            if group != "donor"
        }
        all_stats[mode] = report
    all_stats["guided"]["donor"] = {
        "matches_donor": sum(r["donor"]["donor"] for r in guided),
        "original": pair([r["donor"] for r in guided]),
    }
    before = read(ROOT.parent / "v16" / "summary.json")["write"]["full"]
    all_stats["v16"] = {k: r["pct"] for k, r in before.items()}
    for k, data in all_stats["guided"]["fixed"].items():
        print(
            k,
            all_stats["v16"].get(k),
            *[all_stats[m]["fixed"].get(k, {}).get("hits") for m in ("short", "answer", "warm")],
            data["hits"],
        )
    links = logs(suffix=".links")
    all_stats["links"] = {}
    for task, entry in links[0].items():
        audit = {k: sum(r[task][k] for r in links) for k in entry if k != "correct_all_positions"}
        audit["correct_all_positions"] = {
            k: sum(r[task]["correct_all_positions"][k] for r in links)
            for k in entry["correct_all_positions"]
        }
        all_stats["links"][task] = audit
    retain = logs(suffix=".retention")
    old = [read(ROOT.parent / "v16" / "results" / f"write-{s}.retention.json") for s in SEEDS]
    prose = [r.pop("prose") for r in retain]
    all_stats["retention"] = {}
    for k in retain[0]:
        item = pair([r[k] for r in retain])
        item["changed_correctness"] = sum(
            a != b
            for r, t in zip(retain, old, strict=True)
            for a, b in zip(r[k]["outcomes"], t[k]["outcomes"], strict=True)
        )
        all_stats["retention"][k] = item
    all_stats["prose"] = {
        "symbols_per_seed": prose[0]["count"],
        "v15": mean(r["base_bpc"] for r in prose),
        "v16": mean(r["prose"]["v16_bpc"] for r in old),
        "v17": mean(r["v17_bpc"] for r in prose),
    }
    transfer = logs(suffix=".transfer")
    all_stats["transfer"] = {k: pair([r[k] for r in transfer]) for k in ("four", "auto", "sixteen")}
    all_stats["transfer"]["auto"].update(
        steps=mean(r["mean_steps"] for r in transfer), capped=sum(r["capped"] for r in transfer)
    )
    print("Transfer", all_stats["transfer"])
    print("Retention", all_stats["retention"], all_stats["prose"])
    print("Unlink", all_stats["guided"]["unlink"])
    print("8 copies", all_stats["guided"]["automatic"]["extra_8"])
    (ROOT / "summary.json").write_text(json.dumps(all_stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
