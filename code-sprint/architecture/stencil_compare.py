"""Analyze the frozen mixed stencil experiment; read validation curves only."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_curves(path, plan, seed):
    data = json.loads(path.read_text())
    if data["split"] != "mixed validation, not test":
        raise ValueError(f"{path}: only mixed validation is supported")
    if data["settings"] != dict(plan["settings"], seed=seed) or data["generation"] != plan["generation"]:
        raise ValueError(f"{path}: different settings")
    runs = {}
    for trial in data["runs"].values():
        model = trial["model"]
        if model not in (plan["model"], *plan["controls"]):
            continue
        if model in runs or trial["address_loss"] != 0:
            raise ValueError(f"{path}: duplicate or altered recipe")
        if [p["step"] for p in trial["points"]] != plan["steps"]:
            raise ValueError(f"{path}: different checkpoint schedule")
        runs[model] = trial
    return runs


def brief(point):
    if point["n"] != 1146 or point["passed"] != sum(point["by_task"].values()):
        raise ValueError("Inconsistent totals")
    return dict(step=point["step"], train_cpu_sec=point["train_cpu_sec"],
                no_repair=point["passed"] - point["by_task"].get("repair", 0),
                passed=point["passed"])


def budget_point(points, target, strict):
    eligible = [p for p in points if not strict or p["train_cpu_sec"] <= target]
    if not eligible:
        return None
    return min(eligible, key=lambda p: (abs(p["train_cpu_sec"] - target), p["step"]))


def paired_cost(left, right):
    target = min(left[-1]["train_cpu_sec"], right[-1]["train_cpu_sec"])
    result = {"target_sec": target}
    for mode, strict in (("closest", False), ("strict_cap", True)):
        result[mode] = {}
        for role, points in (("stencil", left), ("control", right)):
            obs = budget_point(points, target, strict)
            result[mode][role] = None if obs is None else brief(obs)
    return result


def final(trial):
    point = trial["points"][-1]
    return dict(**brief(point), params=trial["params"], by_task=point["by_task"],
                wording=sum(v for k, v in point["by_challenge"].items() if "wording" in k),
                exact=point["exact"], syntax=point["syntax"], capped=point["capped"],
                generated_tokens=point["generated_tokens"], gen_cpu_sec=point["gen_cpu_sec"])


def analyze(plan, controls, candidates):
    if set(candidates) != {plan["model"]} or set(controls) != set(plan["controls"]):
        raise ValueError("Missing or unexpected runs")
    stencil = candidates[plan["model"]]
    all_models = {**candidates, **controls}
    for control in controls.values():
        for a, b in zip(stencil["points"], control["points"]):
            if any(a[k] != b[k] for k in ("step", "examples", "target_tokens", "n")):
                raise ValueError("Mismatched paired budgets")
    return dict(final={k: final(v) for k, v in all_models.items()},
                matched_cpu={k: paired_cost(stencil["points"], v["points"])
                             for k, v in controls.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).parent
    parser.add_argument("--controls", type=Path, default=root, help="Folder of mixed_curves_SEED.json")
    parser.add_argument("--candidates", type=Path, default=root, help="Folder of stencil_curves_SEED.json")
    parser.add_argument("--out", type=Path, default=root / "stencil_comparison.json")
    parser.add_argument("--replication", action="store_true", help="Allow fresh timings for replicated controls")
    args = parser.parse_args()
    protocol = root / "stencil_plan.json"
    plan = json.loads(protocol.read_text())
    result = dict(protocol_sha256=digest(protocol), split="mixed validation, not test",
                  replicated_controls=args.replication, seeds={})
    for seed in plan["seeds"]:
        control = args.controls / f"mixed_curves_{seed}.json"
        candidate = args.candidates / f"stencil_curves_{seed}.json"
        if not args.replication and digest(control) != plan["files"][control.name]:
            raise ValueError(f"{control}: changed after freezing")
        data = analyze(plan, read_curves(control, plan, seed), read_curves(candidate, plan, seed))
        result["seeds"][str(seed)] = dict(control_sha256=digest(control),
                                          candidate_sha256=digest(candidate), **data)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
