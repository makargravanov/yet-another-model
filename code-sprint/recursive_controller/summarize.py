"""Aggregate only scalar metrics and data fingerprints, never raw outputs."""
import hashlib
import json
from pathlib import Path


ROOT = Path("recursive_controller")
FOLDS = {
    "broad": Path("broad_mix/cache/broad-val.jsonl"),
    "mbpp": Path("benchmark/cache/mbpp/val.jsonl"),
    "synthetic": Path("combined/cache/val.jsonl"),
}


def read(path):
    return json.loads(path.read_text())


def main():
    report = {"folds": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in FOLDS.items()},
              "runs": {}}
    for seed in (17, 83):
        common = set()
        for arch in ("dual", "dual-recursive", "stencil", "rotary"):
            name = f"{arch}-{seed}"
            root = ROOT / "runs" / name
            config = read(root / "config.json")
            events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            training = next(x for x in reversed(events) if x["event"] == "train")
            if training["step"] != 600:
                raise ValueError(f"{name}: unfinished")
            common.add(json.dumps({
                "fingerprints": config["fingerprints"],
                **{k: training[k] for k in ("examples", "source_tokens", "target_tokens")},
            }, sort_keys=True))
            fold_metrics = {}
            for fold in FOLDS:
                score = read(root / f"{fold}.score.json")
                decoding = read(root / f"{fold}.jsonl.metrics.json")
                if decoding["input_sha256"] != report["folds"][fold]:
                    raise ValueError(f"{name}: evaluation data mismatch")
                fold_metrics[fold] = {
                    **{k: score[k] for k in ("passed", "n", "syntax_rate")},
                    **{k: decoding[k] for k in ("cpu_sec", "generated_tokens")},
                }
            run = {"params": config["params"], "train_cpu_sec": training["train_cpu_sec"],
                   "source_tokens": training["source_tokens"], "target_tokens": training["target_tokens"],
                   "folds": fold_metrics}
            report["runs"][name] = run
            print(name, run)
        if len(common) != 1:
            raise ValueError(f"{seed}: mismatched paired data exposure")
    (ROOT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
