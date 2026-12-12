"""Aggregate wording-mix results for two paired seeds without raw predictions."""
import json
from pathlib import Path

from benchmark.evaluate import read_jsonl
from broad_edit_action.report import stats


RUNS = Path("broad_edit_action/runs")
CACHE = Path("broad_edit_action/cache")
FOLDS = {
    "val": Path("broad_edit/cache/val.jsonl"),
    "semantic": CACHE / "semantic.jsonl",
    "novel": CACHE / "semantic-mix/novel.jsonl",
}


def main():
    report = {}
    tasks = {fold: read_jsonl(path) for fold, path in FOLDS.items()}
    for seed in (17, 83):
        report[seed] = {}
        for variant in ("original", "mixed"):
            report[seed][variant] = {}
            exposures = []
            for arch in ("stencil", "rotary"):
                run = RUNS / f"{arch}-semantic-mix-{seed}"
                train = RUNS / f"{arch}-{seed}" if variant == "original" else run
                config = json.loads((train / "config.json").read_text())
                end = [json.loads(s) for s in (train / "events.jsonl").read_text().splitlines()][-1]
                if config["steps"] != 1800 or end["step"] != 1800 or config["seed"] != seed:
                    raise ValueError(f"{train}: incorrect run or unfinished")
                row = {mode: stats(run, f"{variant}-{mode}", fold) for mode, fold in tasks.items()}
                row["train_cpu_sec"] = end["train_cpu_sec"]
                row["parameters"] = config["params"]
                exposure = {k: end[k] for k in ("examples", "target_tokens", "source_tokens")}
                exposure["fingerprints"] = config["fingerprints"]
                exposures.append(exposure)
                row["training"] = exposure
                report[seed][variant][arch] = row
            if exposures[0] != exposures[1]:
                raise ValueError(f"Unmatched training exposures for {seed=} {variant=}")
    path = Path("broad_edit_action/semantic-two-seed.json")
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
