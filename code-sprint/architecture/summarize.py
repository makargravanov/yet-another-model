"""Condense completed validation runs into a weight-free, auditable JSON report."""
import argparse
import json
from pathlib import Path


def brief(score):
    n = score["n"]
    return dict(n=n, passed=score["passed"], exact=round(n * score["exact_match"]),
                valid=round(n * score["syntax_rate"]),
                by_challenge={name: row["passed"] for name, row in score["by_challenge"].items()})


def completed(directory):
    config = json.loads((directory / "config.json").read_text())
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    final = events[-1]
    if final.get("event") != "train" or final["step"] != config["steps"]:
        raise ValueError(f"{directory.name} is not complete")
    gen = json.loads((directory / "val.jsonl.metrics.json").read_text())
    if gen["step"] != final["step"] or gen["input_sha256"] != config["fingerprints"]["val"]:
        raise ValueError(f"Inconsistent generation metadata for {directory.name}")
    result = dict(run=directory.name, model=config["model"], seed=config["seed"],
                  params=config["params"], width=config["width"], vocab=config["embedding"][0],
                  symbols=config.get("symbols", 0), presteps=config["presteps"],
                  address_loss=config.get("address_loss", 0),
                  byte_rate=config.get("byte_rate", 0), move_header=config.get("move_header", 0),
                  steps=config["steps"], target_tokens=final["target_tokens"],
                  train_cpu_sec=final["train_cpu_sec"], gen_cpu_sec=round(gen["cpu_sec"], 4),
                  greedy_tokens=gen["generated_tokens"], capped=gen["capped"],
                  **brief(json.loads((directory / "val-summary.json").read_text())))
    wording = directory / "wording.json"
    if wording.exists():
        probe = json.loads(wording.read_text())
        result["wording"] = {name: score["passed"] for name, score in probe["variants"].items()}
    return result, config


def matched(path):
    result = json.loads(path.read_text())
    pair = dict(run=path.parent.name, seed=result["seed"], cpu_cap=result["budget_cpu_sec"])
    for arm in ("left", "right"):
        entry = result[arm]
        pair[arm] = dict(model=entry["model"], step=entry["step"], params=entry["params"],
                         train_cpu_sec=entry["cpu_sec"], **brief(entry))
    return pair


def summarize(root):
    runs = []
    fingerprints = {}
    for score in sorted(root.glob("*/val-summary.json")):
        record, config = completed(score.parent)
        if config["steps"] != 1200 or config["batch"] != 24 or config["lr"] != 0.002:
            raise ValueError(f"Different training settings in {record['run']}")
        for key, value in config["fingerprints"].items():
            if key in fingerprints and fingerprints[key] != value:
                raise ValueError(f"Inconsistent {key} fingerprint")
            fingerprints[key] = value
        runs.append(record)
    pairs = [matched(path) for path in sorted(root.glob("matched-*/summary.json"))]
    return dict(split="pipeline validation, not test", fingerprints=fingerprints, steps=1200,
                batch=24, lr=0.002, seed_protocol="Paired model comparisons within each seed",
                generation="greedy; max 192 tokens; batch 48; one CPU thread",
                runs=runs, matched_cpu=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path(__file__).with_name("runs"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("validation.json"))
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.runs), indent=2) + "\n", encoding="utf-8")
