"""Build the validation chart from the training logs (optional matplotlib)."""

import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.use("Agg")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": "#1b2a46",
        "axes.labelcolor": "#56667c",
        "xtick.color": "#56667c",
        "ytick.color": "#56667c",
    }
)

lines = [
    ("dense", "Transformer", "#305ab9", "o"),
    ("graph", "Граф + Transformer", "#d05b24", "s"),
    ("recurrent", "Граф + GRU + память", "#00816e", "^"),
]
fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.85))
fig.subplots_adjust(left=0.052, right=0.985, bottom=0.22, top=0.72, wspace=0.20)
fig.text(0.032, 0.9, "Обучение на парах «текст ↔ Python»", size=19, weight="bold")
fig.text(
    0.032,
    0.828,
    "Точные ответы на валидации, %    /    64 примера на задачу    /    32 примера за шаг",
    size=11,
    color="#56667c",
)
for i, (ax, title, keys) in enumerate(
    zip(
        axes,
        ("Текст → код", "Код → текст", "Поздний вопрос о значении"),
        (["write_known"], ["describe_known"], ["print_0"]),
    )
):
    ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=10)
    ax.set_ylim(-4, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xscale("log")
    ax.set_xticks(
        [10, 50, 100, 250, 500, 1000, 2400], labels=["10", "50", "100", "250", "500", "1k", "2,4k"]
    )
    ax.tick_params(axis="both", length=0, pad=6, labelsize=9)
    ax.grid(axis="y", color="#dce4ef", linewidth=0.9)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Шагов обучения", labelpad=8)
    for name, label, color, marker in lines:
        runs = [json.loads(p.read_text())["history"] for p in sorted(Path(".").glob(name + "-*.json"))]
        steps = [e["step"] for e in runs[0]]
        values = [
            mean(e["dev"][key] for e in batch for key in keys) * 100 / 64
            for batch in zip(*runs, strict=True)
        ]
        ax.plot(
            steps,
            values,
            color=color,
            marker=marker,
            markersize=4,
            linewidth=2,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=f"{label}  (n={len(runs)})",
        )
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.012),
    columnspacing=3,
    handlelength=2.8,
)
fig.savefig("learning.png", dpi=150, facecolor="white")
