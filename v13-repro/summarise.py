"""Generate RESULTS.md from actual runs; examples are printed verbatim."""
import json
from pathlib import Path


def load(name):
    return json.loads((Path("runs") / (name + ".json")).read_text())


def measures(run):
    rows = list(run["test"].values())
    return f'{rows[0]["bpc"]:.3f} / {rows[1]["bpc"]:.3f}'


def report():
    lines = ["# Результаты v13-repro", "",
             "Книги в порядке: «Хаджи-Мурат» / «Смерть Ивана Ильича». BPC ниже — лучше.", "",
             "## Проза: 750 шагов, 1 536 000 символов на запуск", "",
             "| Seed | Модель | Параметры | BPC по книгам | Верный символ | CPU, с |",
             "|---:|---|---:|---:|---:|---:|"]
    for seed in (17, 83):
        for kind in ("transformer", "gru", "graph"):
            run = load(f"prose-{kind}-{seed}")
            a, b = [v["accuracy"] * 100 for v in run["test"].values()]
            params = run["params"]
            if kind == "gru":
                params -= 96 * 96 + 96 * 192 + 96  # inactive read projection and gate
            lines.append(f'| {seed} | {kind} | {params} | {measures(run)} | {a:.1f}% / {b:.1f}% | '
                         f'{run["curve"][-1]["cpu_seconds"]:.1f} |')
        graph = load(f"prose-graph-{seed}")
        bpc = measures({"test": graph["test_edges_disabled"]})
        delta = graph["stream_max_logit_delta"]
        lines.extend([f"", f"Seed {seed}: отключение рёбер на тех же весах даёт {bpc} BPC. "
                      f"Расхождение логитов между целым входом и частями: {delta:.3g}.", ""])
    # Keep ablation notes out of the main table.
    table = [line for line in lines if line and not line.startswith("Seed ")]
    notes = [line for line in lines if line.startswith("Seed ")]
    lines = [*table[:1], "", *table[1:3], "", *table[3:], "", *notes]
    cpu = load("matched-cpu")
    lines.extend(["", "## Проза: бюджет CPU трансформера", "",
                  "Для графа и GRU берётся последний сохранённый шаг, не превысивший этот бюджет. "
                  "Шаги сохранения через 125, поэтому бюджет используется не полностью.", "",
                  "| Seed | Transformer, BPC / CPU | Graph, BPC / CPU / шаг | GRU, BPC / CPU / шаг |",
                  "|---:|---|---|---|"])
    for seed, row in cpu.items():
        trf = f'{measures(dict(test=row["transformer"]))}; {row["budget_seconds"]:.1f} с'
        cells = [f'{measures(row[m])}; {row[m]["cpu_seconds"]:.1f} с; {row[m]["step"]}'
                 for m in ("graph", "gru")]
        lines.append(f"| {seed} | {trf} | {' | '.join(cells)} |")
    lines.extend(["", "## После дообучения", "",
                  "Точное совпадение и оба правильных ответа на тот же контекст.", "",
                  "| Seed | Модель | Русский QA | Обе реплики QA | Python | Обе реплики Python |",
                  "|---:|---|---:|---:|---:|---:|"])
    for seed in (17, 83):
        for kind in ("transformer", "graph"):
            run = load(f"mixed-{kind}-{seed}")
            q, p = [run["tasks"][name] for name in ("qa", "python")]
            lines.append(f'| {seed} | {kind} | {q["correct"]}/{q["total"]} | {q["both"]}/{q["pairs"]} | '
                         f'{p["correct"]}/{p["total"]} | {p["both"]}/{p["pairs"]} |')
    lines.extend(["", "## Примеры", "",
                  "Температура 0,75, top-12, посимвольная выборка. В других условиях вывод меняется."])
    for kind in ("transformer", "gru", "graph"):
        run = load(f"prose-{kind}-17")
        for prompt, out in run["samples"]:
            lines.extend(["", f"**{kind}**", "", f"`{prompt}` → `{out}`"])
    for kind in ("transformer", "graph"):
        run = load(f"mixed-{kind}-17")
        for family in ("qa", "python"):
            lines.extend(["", f"**{kind}: {family}**", ""])
            for p, y, predicted in run["tasks"][family]["examples"][:2]:
                lines.extend(["```text", p + predicted, f"Ожидалось: {y}", "```", ""])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("RESULTS.md").write_text(report())
