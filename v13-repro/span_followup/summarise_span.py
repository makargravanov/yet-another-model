"""Rebuild compact result tables; fail if models saw different sampled data."""
import json
from pathlib import Path


def main():
    report = []
    for seed in (17, 83):
        hashes = set()
        for mode in ("later", "transformer", "timing", "span"):
            root = Path("runs") / f"{mode}-{seed}"
            run = json.loads(root.with_suffix(".json").read_text())
            test = json.loads(root.with_suffix(".test.json").read_text())
            hashes.add((run["data_sha256"], run["order_sha256"]))
            last = run["curve"][-1]
            report.append((mode, seed, run, test, last))
        assert len(hashes) == 1, "mismatched training data or order"
    labels = list(report[0][3])
    print("Число правильных ответов из 512 и число успешных четвёрок из 256.")
    print()
    print("| Модель | Seed | Параметры | CPU, с | Val /512 | " + " | ".join(labels) + " |")
    print("|---|" + "---:|" * (len(labels)+4))
    for mode, seed, run, test, last in report:
        scores = [f'{t["correct"]}, {t["all_four"]}' for t in test.values()]
        print(f'| {mode} | {seed} | {run["active_params"]} | {last["cpu"]:.1f} | '
              f'{last["validation"]["correct"]} | ' + " | ".join(scores) + " |")
    print()
    print("Вмешательства на готовых весах span: успешные четвёрки из 256.")
    print()
    print("| Seed | Настройка | " + " | ".join(labels) + " |")
    print("|---:|---|" + "---:|" * len(labels))
    for mode, seed, run, test, last in report:
        if mode == "span":
            for variant in ["full", *test[labels[0]]["ablate"]]:
                results = [t if variant == "full" else t["ablate"][variant] for t in test.values()]
                print(f"| {seed} | {variant} | " + " | ".join(str(t["all_four"]) for t in results) + " |")


if __name__ == "__main__":
    main()
