"""Generate the README chart from the saved evaluations."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "summary.json").read_text())
ink, muted, teal, blue = "#162942", "#485D76", "#087767", "#4061B3"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
    }
)
fig = plt.figure(figsize=(13, 6), facecolor="#F8FAFD")
fig.text(0.04, 0.91, "v17   /   Чтение имён и выбор числа шагов", weight="bold", fontsize=21)
fig.text(
    0.04,
    0.846,
    "Два запуска обучения. Засчитывается точное совпадение цифры и перевода строки.",
    fontsize=12,
    color=muted,
)
fig.text(0.04, 0.74, "Имена после трёх копирований", fontsize=14, weight="bold")
fig.text(0.04, 0.692, "Точность при четырёх шагах на символ", color=muted)
fig.text(0.605, 0.74, "Программы с перезаписями", fontsize=14, weight="bold")
fig.text(0.605, 0.692, "12 переменных, 8 перезаписей, 4 вопроса", color=muted)

a = fig.add_axes([0.171, 0.168, 0.363, 0.386])
keys = ["fresh", "prefix", "suffix", "middle", "anagram", "full_names"]
labels = ["Новые буквы", "item_x", "x_item", "val_x_ref", "Анаграммы", "Имя и фамилия"]
matrix = [[data[m]["fixed"][k]["percent"] for m in ["answer", "warm", "guided"]] for k in keys]
colors = LinearSegmentedColormap.from_list("acc", ["#E8EEF8", "#A8DED7", "#066B62"])
a.imshow(matrix, aspect="auto", cmap=colors, vmin=0, vmax=100)
a.xaxis.tick_top()
a.set(
    xticks=range(3),
    xticklabels=["Без разметки", "Первые 125", "Все 750"],
    yticks=range(6),
    yticklabels=labels,
)
a.tick_params(length=0, pad=8)
a.spines[:].set_visible(False)
for i, row in enumerate(matrix):
    for j, val in enumerate(row):
        t = f"{val:.1f}".replace(".", ",").removesuffix(",0")
        a.text(
            j, i, t + "%", va="center", ha="center", weight="bold", color="white" if val > 71 else ink
        )
for y in range(len(matrix) - 1):
    a.axhline(y + 0.5, color="#F8FAFD", lw=2)
for x in (0.5, 1.5):
    a.axvline(x, color="#F8FAFD", lw=2)
fig.text(
    0.04, 0.077, "В колонках указаны шаги обучения с разметкой фрагментов.", color=muted, fontsize=10
)
b = fig.add_axes([0.615, 0.18, 0.335, 0.396], facecolor="none")
b.set(xlim=(0, 109), ylim=(2.65, -0.55))
b.axis("off")
for i, (k, title) in enumerate([("four", "4 шага"), ("sixteen", "16 шагов"), ("auto", "Автоматически")]):
    r = data["transfer"][k]
    color = teal if k == "auto" else blue
    b.barh(i, 100, height=0.20, color="#DFE6F1")
    b.barh(i, r["percent"], height=0.20, color=color)
    b.text(0, i - 0.36, title, weight="bold", fontsize=11, va="center")
    b.text(
        100,
        i - 0.36,
        f"{r['percent']:.1f}%".replace(".", ","),
        color=color,
        ha="right",
        weight="bold",
        va="center",
    )
    b.text(0, i + 0.315, f"{r['hits']} из {r['n']} ответов", color=muted, fontsize=10.4, va="center")
fig.text(0.605, 0.077, "Автоматически в среднем 3,89 шага до цифры.", color=muted, fontsize=10)
fig.savefig(ROOT / "objects.png", dpi=135)
