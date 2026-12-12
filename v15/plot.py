"""Draw from summary.json and real streaming traces, without running PyTorch."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
INK = "#132f43"
MUTED = "#415b70"
COLORS = ["#e2f1f0", "#a7d3ce", "#63a6a0", "#28776f", "#00524f"]


def draw():
    stats = json.loads((ROOT / "summary.json").read_text())["models"]
    traces = json.loads((ROOT / "results" / "traces.json").read_text())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 5.7), gridspec_kw={"width_ratios": [1.18, 1]})
    fig.subplots_adjust(top=0.69, bottom=0.28, left=0.06, right=0.96, wspace=0.31)
    fig.text(0.055, 0.895, "Сколько раз модель обращается к памяти", fontsize=21, weight="bold")
    fig.text(
        0.055,
        0.824,
        "Один и тот же код, два запуска обучения. Оба контроллера выбирали от одного до пяти чтений на символ.",
        color=MUTED,
        fontsize=11.5,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    left.set_title("Чтения при запросе print(a)", loc="left", fontsize=13, weight="bold", pad=22)
    rows = [traces[f"adaptive-{s}"][6] for s in (17, 83)]
    assert all(r["question"] == "print(a)\n" for r in rows)
    steps = [r["steps"][len(r["facts"]) : len(r["facts"]) + 9] for r in rows]
    left.imshow(steps, aspect="auto", cmap=ListedColormap(COLORS), vmin=1, vmax=5)
    left.set_xticks(range(9), list("print(a)") + ["↵"], fontfamily="DejaVu Sans Mono", fontsize=14)
    left.set_yticks([0, 1], ["17", "83"])
    left.xaxis.tick_top()
    left.set_xticks([i - 0.5 for i in range(10)], minor=True)
    left.set_yticks([0.5], minor=True)
    left.grid(which="minor", color="white", lw=2)
    left.tick_params(which="minor", length=0)
    for i, row in enumerate(steps):
        for j, v in enumerate(row):
            left.text(
                j,
                i,
                str(v),
                weight="bold",
                color="white" if v > 3 else INK,
                ha="center",
                va="center",
                fontsize=14,
            )
    left.set_position([0.079, 0.39, 0.415, 0.225])
    left.text(0, -0.34, "Присваивания в примере", transform=left.transAxes, fontsize=10, color=MUTED)
    left.text(
        0,
        -0.63,
        "n = 8 → x = n → z = x → a = z",
        transform=left.transAxes,
        fontsize=12,
        family="DejaVu Sans Mono",
    )
    left.text(
        0,
        -0.93,
        "k = 9 → y = k → b = y → v = b",
        transform=left.transAxes,
        fontsize=12,
        family="DejaVu Sans Mono",
    )
    right.set_title("Верно отвечено на оба вопроса", loc="left", fontsize=13, weight="bold", pad=19)
    for key, label, c, shift in [
        ("fixed", "Всегда два чтения", "#a85227", -0.13),
        ("adaptive", "Со штрафом", "#00776e", 0.13),
    ]:
        ys = [stats[key]["tasks"][f"ask_{i}"]["all_questions_correct"] for i in range(4)]
        xs = [i + shift for i in range(4)]
        right.bar(xs, ys, width=0.22, color=c, label=label)
        for x, y in zip(xs, ys):
            right.text(x, y + 1.1, f"{y:.1f}".replace(".", ","), ha="center", color=c, fontsize=10)
    right.grid(axis="y", color="#dbe5eb")
    right.set_axisbelow(True)
    right.set_xticks(range(4))
    right.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    right.set_ylim(0, max(45, right.get_ylim()[1] + 6))
    right.set_xlabel("Число копирований до запрошенного значения", labelpad=8)
    right.legend(loc="upper right", frameon=False, fontsize=10)
    fig.text(
        0.055,
        0.065,
        "Слева первый пример выборки. Справа среднее двух запусков на 128 программах с двумя независимыми цепочками.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(ROOT / "reads.png", dpi=145)


if __name__ == "__main__":
    draw()
