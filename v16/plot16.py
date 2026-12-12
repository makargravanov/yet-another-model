"""Render the Russian results figure directly from summary.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
s = json.loads((ROOT / "summary.json").read_text())
ink, muted, teal, blue = "#132746", "#4C6177", "#00866B", "#4568BE"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
    }
)
fig = plt.figure(figsize=(13, 6.3), facecolor="#F8FAFD")
fig.text(0.05, 0.919, "v16    /    Рабочая память между сообщениями", fontsize=21, weight="bold")
fig.text(
    0.05,
    0.852,
    "128 программ  ×  2 вопроса  ×  2 запуска обучения.  Засчитывается точное совпадение цифры и перевода строки.",
    color=muted,
    fontsize=12,
)
a = fig.add_axes([0.085, 0.235, 0.356, 0.45])
b = fig.add_axes([0.654, 0.235, 0.278, 0.45])
fig.text(0.05, 0.748, "Когда пришёл вопрос", fontsize=15, weight="bold")
fig.text(0.05, 0.703, "Три копирования. От вопроса до цифры один шаг.", fontsize=10.8, color=muted)
fig.text(0.535, 0.748, "Как меняется точность", fontsize=15, weight="bold")
fig.text(
    0.535, 0.703, "Весь текст сразу. У v16 четыре шага до первой цифры.", fontsize=10.8, color=muted
)
for ax in (a, b):
    ax.spines[:].set_visible(False)
    ax.set_facecolor("none")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
for mode, label, c in (("read", "Только чтение", blue), ("write", "С записью", teal)):
    vals = [s[mode]["early"][str(i)]["pct"] for i in range(4)]
    a.plot(range(4), vals, "o-", lw=3, ms=8, color=c, label=label)
    for i, v in enumerate(vals):
        if mode == "write" or i == 0:
            a.annotate(
                (f"{v:.1f}%" if v else "0%").replace(".", ","),
                (i, v),
                xytext=(-18 if i == 2 else 18 if i == 3 else 0, 10 if v < 90 else -21),
                textcoords="offset points",
                ha="center",
                color=c,
                weight="bold",
                fontsize=10,
            )
a.set(xlim=(-0.22, 3.3), ylim=(-5, 103), xticks=range(4), yticks=[0, 25, 50, 75, 100])
a.yaxis.set_major_formatter(PercentFormatter(100))
a.grid(axis="y", color="#D8E0EA")
a.set_xlabel("Шагов до вопроса", labelpad=9)
a.legend(loc="upper left", frameon=False, fontsize=10)
keys = ["ask_3", "fresh", "prefix", "copy_and_reassign", "extra_8"]
labels = ["3 копирования", "Новые буквы", "Имена item_x", "Смена значения¹", "8 копирований"]
for model, tag, color, y in (
    (s["v15"], "v15", blue, -0.155),
    (s["write"]["full"], "v16 с записью", teal, 0.155),
):
    vals = [model[k]["pct"] for k in keys]
    bb = b.barh([i + y for i in range(len(vals))], vals, height=0.247, color=color, label=tag)
    b.bar_label(
        bb, labels=[f"{v:.1f}%".replace(".", ",") for v in vals], padding=4, fontsize=9.5, color=color
    )
b.set(
    xlim=(0, 107),
    xticks=[0, 25, 50, 75, 100],
    yticks=range(len(labels)),
    yticklabels=labels,
    ylim=(4.53, -0.52),
)
b.tick_params(axis="y", labelsize=10)
b.xaxis.set_major_formatter(PercentFormatter(100))
b.grid(axis="x", color="#D8E0EA")
b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.101), ncol=2, frameon=False, fontsize=10)
fig.text(
    0.05,
    0.052,
    "¹ После копирования меняется значение исходной переменной. В тесте на 8 копирований также добавлены новые буквы.",
    fontsize=10,
    color=muted,
)
fig.savefig(ROOT / "memory.png", dpi=160)
