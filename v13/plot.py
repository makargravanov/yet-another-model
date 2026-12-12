"""Replot stored validation histories. No corpus, training or PyTorch required."""

import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

STYLES = [
    ("graph", "Граф + GRU", "#006e75", "o", "-"),
    ("gru", "GRU", "#6a49aa", "s", (0, (4, 2))),
    ("transformer", "Transformer", "#be501f", "D", "-"),
]


def plot():
    mpl.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": "#203044",
            "axes.labelcolor": "#293e52",
            "xtick.color": "#435b6d",
            "ytick.color": "#435b6d",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.25), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.75, wspace=0.10, bottom=0.22)
    fig.text(0.085, 0.91, "Как модели учились на прозе Толстого", fontsize=19, weight="bold")
    fig.text(0.085, 0.83, "Проверка на «Казаках»   /   Биты на символ, меньше — лучше", fontsize=11.5)
    for name, title, color, marker, linestyle in STYLES:
        runs = [json.loads(Path(f"{name}-{s}.json").read_text())["history"] for s in (17, 83)]
        pairs = [(a, b) for a, b in zip(*runs, strict=True) if a["step"] >= 100]
        for ax, xkey in zip(axes, ("step", "cpu")):
            xs = [mean(p[xkey] for p in pair) for pair in pairs]
            ys = [mean(p["dev_bpc"] for p in pair) for pair in pairs]
            ax.plot(
                xs,
                ys,
                marker=marker,
                mec=color,
                mfc="white",
                mew=1.5,
                ms=5,
                lw=2.2,
                ls=linestyle,
                label=title,
                c=color,
            )
    for ax, xlabel in zip(axes, ("Шаги оптимизатора", "Процессорное время обучения, с")):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel, labelpad=11)
        ax.grid(axis="y", color="#dce4ec", lw=1)
        ax.set_xlim(left=0)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.1f}".replace(".", ",")))
    axes[0].set_ylim(bottom=2.48)
    axes[0].xaxis.set_major_locator(MultipleLocator(500))
    axes[1].xaxis.set_major_locator(MultipleLocator(50))
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.93),
        frameon=False,
        ncol=3,
        fontsize=11,
        columnspacing=1.2,
    )
    fig.text(
        0.085,
        0.047,
        "Среднее двух запусков с шага 100. На каждом шаге 1 536 предсказаний. Время проверки исключено.",
        color="#435b6d",
        fontsize=10,
    )
    fig.savefig("learning.png", dpi=160)


if __name__ == "__main__":
    plot()
