"""Reproduce the tables from the raw logs. No training data or PyTorch required."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 83)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(mode, suffix=""):
    return [read(ROOT / "results" / f"{mode}-{s}{suffix}.json") for s in SEEDS]


def pool(items):
    hits = [r["hits"] for r in items]
    n = sum(r["n"] for r in items)
    data = {"per_seed": hits, "hits": sum(hits), "n": n, "pct": round(100 * sum(hits) / n, 3)}
    if "joint" in items[0]:
        joint = sum(r["joint"] for r in items)
        groups = sum(r["groups"] for r in items)
        data.update(joint=joint, groups=groups, joint_pct=round(100 * joint / groups, 3))
        for r in items:
            assert r["hits"] == r["outcomes"].count("1") and r["n"] == len(r["outcomes"])
    if "mean_steps_first" in items[0]:
        for key in ("mean_steps_first", "mean_before"):
            data[key] = round(sum(r[key] * r["n"] for r in items) / n, 4)
        data["capped_first"] = sum(r["capped_first"] for r in items)
    return data


def table(raw):
    return {task: pool([r[task] for r in raw]) for task in raw[0]}


def main():
    result = {"seeds": SEEDS}
    old = [read(ROOT.parent / "v15" / "results" / f"adaptive-{seed}.json")["tasks"] for seed in SEEDS]
    for mode in ("write", "read"):
        runs = rows(mode)
        audits = rows(mode, ".auto")
        report = {key: table([r[key] for r in runs]) for key in ("full", "early", "depths")}
        report["delayed_overwrite"] = table([r.pop("delayed_overwrite") for r in audits])
        report["auto"] = table(audits)
        result[mode] = report
        if mode == "write":
            report["swap"] = pool([r["swap"] for r in runs])
            report["swap"]["matches_donor"] = sum(r["swap"]["matches_donor"] for r in runs)
            report["ablate"] = table([r["ablate"] for r in runs])
            result["v15"] = table([r["baseline"] for r in runs])
            for base, run in zip(old, runs, strict=True):
                for k, stats in run["baseline"].items():
                    if k in base:
                        assert stats["outcomes"] == base[k]["outcomes"], k
    retain = rows("write", ".retention")
    prose = [r.pop("prose") for r in retain]
    result["retention"] = table(retain)
    for k, stats in result["retention"].items():
        stats["changed_correctness"] = sum(
            a != b
            for r, base in zip(retain, old, strict=True)
            for a, b in zip(r[k]["outcomes"], base[k]["outcomes"], strict=True)
        )
    result["prose"] = {
        "symbols_per_seed": prose[0]["count"],
        **{k: mean(r[k] for r in prose) for k in ("base_bpc", "v16_bpc")},
    }
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name in (
        "ask_3",
        "extra_4",
        "extra_6",
        "extra_8",
        "fresh",
        "prefix",
        "suffix",
        "copy_and_reassign",
        "overwrite",
    ):
        print(
            name,
            *[
                row[name]["pct"]
                for row in (result["v15"], result["read"]["full"], result["write"]["full"])
            ],
        )
    for name in ("ask_0", "ask_1", "ask_2", "ask_3", "auto_delayed", "auto_early"):
        print(name, result["write"]["auto"][name])
    print("swap", result["write"]["swap"])
    print("prose", result["prose"])


if __name__ == "__main__":
    main()
