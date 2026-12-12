"""Draw the balanced trial from summary.json. Only matplotlib is needed."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
BLUE = "#006c73"
RUST = "#b84618"
INK = "#192f44"
GREY = "#486276"


def plot():
    stats = json.loads((ROOT / "summary.json").read_text())["stages"]["balanced"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.labelcolor": GREY,
            "axes.titlecolor": INK,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.2, 5.75), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    fig.subplots_adjust(left=0.065, right=0.935, top=0.69, bottom=0.225, wspace=0.75)
    fig.text(0.055, 0.90, "Как меняется точность за пределами обучения", fontsize=20, weight="bold")
    fig.text(
        0.055,
        0.827,
        "Одинаковое дообучение обеих версий на смеси прозы, вопросов и кода. Указана доля точных ответов.",
        color=GREY,
        fontsize=12,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    left.set_title("Поиск значения переменной", loc="left", weight="bold", pad=16, fontsize=13)
    gaps = (0, 1, 2, 4, 8, 16)
    left.axvspan(-0.35, 2.4, color="#eaf1f4")
    left.text(1.02, 19, "Обучение", ha="center", color=GREY, fontsize=10)
    for version, color, style, marker in (("v13", RUST, "--", "s"), ("v14", BLUE, "-", "o")):
        values = [stats[version]["accuracy"][f"spaces_{gap}"]["percent"] for gap in gaps]
        left.plot(
            range(len(gaps)),
            values,
            linestyle=style,
            color=color,
            lw=2.6,
            marker=marker,
            ms=7,
            mfc="white",
            mew=2,
        )
        left.text(5.2, values[-1], version, va="center", weight="bold", color=color)
    left.set(xticks=range(6), xticklabels=gaps, ylim=(0, 105), xlim=(-0.35, 5.6))
    left.set_xlabel("Пробелов с каждой стороны знака =", labelpad=10)
    left.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    left.grid(axis="y", color="#d6e0e6")
    pairs = stats["v14"]["pairs"]
    right.set_title("Новые пары операций в v14", loc="right", weight="bold", pad=16, fontsize=13)
    labels = [
        "×2 → +3",
        "+3 → −2",
        "−2 → модуль",
        "модуль → смена знака",
        "смена знака → квадрат",
        "квадрат → ×2",
    ]
    for i, pair in enumerate(pairs):
        lo, hi = sorted(x * 100 / 64 for x in pair["by_seed"])
        right.plot([lo, hi], [i, i], color="#a5cecd", lw=6, solid_capstyle="round")
        right.scatter([lo, hi], [i, i], s=39, facecolor="white", edgecolor=BLUE, zorder=3)
        right.scatter([pair["percent"]], [i], s=45, marker="D", color=BLUE, zorder=4)
        label = f"{pair['percent']:.1f}%".replace(".", ",")
        right.text(107, i, label, va="center", color=INK, weight="bold", fontsize=10)
    right.set(
        yticks=range(6),
        yticklabels=labels,
        ylim=(5.5, -0.5),
        xlim=(-2, 107),
        xticks=[0, 25, 50, 75, 100],
    )
    right.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    right.grid(axis="x", color="#d6e0e6")
    right.set_xlabel("Ромб — среднее, кружки — два запуска", labelpad=10)
    fig.text(
        0.055,
        0.048,
        "Слева по 256 ответов на формат в каждом запуске. Справа по 64 функции на пару. У v13 по всем шести парам 0%.",
        fontsize=10.5,
        color=GREY,
    )
    fig.savefig(ROOT / "comparison.png", dpi=140)


if __name__ == "__main__":
    plot()
