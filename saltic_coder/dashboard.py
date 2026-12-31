"""Дашборд прогона картинкой для Телеграма (ZEP-201): как модель учится, по порциям самообучения.

    python -m saltic_coder.dashboard saltic-coder-out/kaggle.log board.png "Saltic Coder v0.5"

Ось — номера порций, а не минуты. Крупная точка — среднее за порцию, бледные — отдельные партии.
Порция попадает на картинку, когда закончилась она и повтор старого за ней.
"""

import json
import math
import re
import sys
from pathlib import Path

from saltic_coder import brief

BENCH = Path(__file__).resolve().parents[1] / "docs" / "bench"  # экзамены прошлых версий
PORTION = re.compile(r"порция (\d+)(?:/\d+ самообучения)?: ")
REWARD = re.compile(r"· награда ([\d.]+)")
LENGTH = re.compile(r"· длина ([\d.]+)")
LOSS = re.compile(r"шаг \d+/\d+ .*· loss ([\d.]+)")

BG, INK, MUTED, GRID, BLUE, PALE = "#fcfcfb", "#0b0b0b", "#5f5e58", "#e8e7e1", "#2a78d6", "#86b6ef"
PANELS = (  # ряд, вопрос, что это, верх шкалы (None — по данным), подпись числа
    (
        "reward",
        "Учится?",
        "reward, средняя награда · должна расти",
        1,
        lambda v: f"{v:.2f}".replace(".", ","),
    ),
    (
        "empty",
        "Время не впустую?",
        "пустые партии: решены все попытки или ни одной · чем ниже, тем лучше",
        100,
        lambda v: f"{v:.0f}%",
    ),
    (
        "length",
        "Не болтает?",
        "completion length, токенов в ответе · не должна резко расти",
        500,
        "{:.0f}".format,
    ),
    (
        "replay",
        "Помнит старое?",
        "loss на повторе старого между порциями · не должен расти",
        None,
        lambda v: f"{v:.2f}".replace(".", ","),
    ),
)


def portions(log):
    """{номер законченной порции: {reward, empty, length, replay: [значения по партиям]}}."""
    rows, now, done = {}, 0, 0
    for line in log.splitlines():
        found = PORTION.search(line)
        if found and int(found.group(1)) > now:  # началась следующая — прошлая закончена
            done, now = now, int(found.group(1))
        if now and "ЭТАП 6/6" in line:  # последняя: следующей за ней нет
            done = now
        if not now:
            continue
        row = rows.setdefault(now, {"reward": [], "empty": [], "length": [], "replay": []})
        batch, loss = brief.BATCH.search(line), LOSS.search(line)
        if batch:
            row["empty"].append(100 * (int(batch.group(2)) in (0, int(batch.group(3)))))
        if loss:
            row["replay"].append(float(loss.group(1)))
        for name, pattern in (("reward", REWARD), ("length", LENGTH)):
            if value := pattern.search(line):
                row[name].append(float(value.group(1)))
    return {k: v for k, v in rows.items() if k <= done and v["reward"]}


def exam(log):
    """Сколько задач бенча решено после обучения; бенч ещё не закончен — None."""
    stage = brief.last(brief.STAGE, log)
    marks = brief.BENCH.findall(log[stage.end() :]) if stage and stage.group(1) == "6" else []
    return marks.count("✓") if len(marks) >= brief.TASKS else None


def past(name, folder=BENCH, n=2):
    """Последние n версий с полным бенчем, кроме этой: [(версия, решено)]. Модели в полном размере
    (full-v…) сравниваются только между собой, сжатые — между собой."""
    found = []
    for f in folder.glob("full-v*.json" if " full-v" in name else "v*.json"):
        tasks = json.loads(f.read_text(encoding="utf-8"))["tasks"]
        if len(tasks) == brief.TASKS and not name.endswith(f" {f.stem}"):
            order = [int(x) for x in re.findall(r"\d+", f.stem)]
            found.append((order, f.stem, sum(t["passed"] > 0 for t in tasks)))
    return [(v, solved) for _, v, solved in sorted(found)[-n:]]


def draw(name, log, path):
    """PNG с дашбордом; ни одной законченной порции — None."""
    rows = portions(log)
    if not rows:
        return None
    import matplotlib as mpl  # noqa: PLC0415 — нужен только для картинки

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "axes.edgecolor": "#c3c2b7"})
    fig = plt.figure(figsize=(10.8, 17.6), dpi=100, facecolor=BG)
    fig.text(0.07, 0.968, name, size=32, weight="bold", color=INK)
    fig.text(0.07, 0.950, "внизу номер порции, точка — её среднее", size=18, color=MUTED)
    panels = [p for p in PANELS if any(r[p[0]] for r in rows.values())]
    tops = [0.788 - 0.183 * i for i in range(len(panels) + 1)]

    def panel(bottom, question, what):
        ax = fig.add_axes([0.12, bottom, 0.74, 0.092], facecolor=BG)
        fig.text(0.07, bottom + 0.092 + 0.028, question, size=25, weight="bold", color=INK)
        fig.text(0.07, bottom + 0.092 + 0.011, what, size=16, color=MUTED)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, labelsize=15, colors="#6b6a64")
        ax.set_axisbelow(True)
        return ax

    for bottom, (key, question, what, top, label) in zip(tops, panels, strict=False):
        ax = panel(bottom, question, what)
        ax.grid(axis="y", color=GRID, lw=1)
        seen = {k: r[key] for k, r in rows.items() if r[key]}
        means = [sum(v) / len(v) for v in seen.values()]
        top = top or math.ceil(max(max(v) for v in seen.values()) * 5) / 5  # noqa: PLW2901
        if key != "empty":  # партия либо пустая, либо нет: разброса у неё не бывает
            for k, v in seen.items():
                xs = [k - 0.38 + 0.76 * i / len(v) for i in range(len(v))]
                ax.plot(xs, v, ".", ms=6, color=BLUE, alpha=0.22, mec="none")
        ax.plot(list(seen), means, color=BLUE, lw=3.5, zorder=4)
        ax.plot(list(seen), means, "o", ms=14, color=BLUE, mec=BG, mew=2.5, clip_on=False, zorder=5)
        ax.text(
            1.02,
            means[-1] / top,
            label(means[-1]),
            transform=ax.transAxes,
            va="center",
            size=22,
            weight="bold",
        )
        ax.set_xlim(0.5, max(rows) + 0.5)
        ax.set_ylim(0, top * 1.02)
        ax.set_xticks(list(rows))
        ax.set_yticks(
            [0, top / 2, top],
            [f"{x:g}".replace(".", ",") + "%" * (key == "empty") for x in (0, top / 2, top)],
        )

    ax = panel(tops[-1], "Экзамен", f"бенч: решено задач из {brief.TASKS}, на них она не учится")
    ax.spines["bottom"].set_visible(False)
    bars = [*past(name), (name.rsplit(" ", 1)[-1], exam(log))]
    for i, (_, solved) in enumerate(bars):
        mine = i == len(bars) - 1
        ax.barh(-i, brief.TASKS, height=0.62, color="#ecebe6")
        ax.barh(-i, solved or 0, height=0.62, color=BLUE if mine else PALE)
        if solved is None:
            ax.text(1, -i, "ещё впереди", va="center", size=16, color=MUTED)
        else:
            ax.text(brief.TASKS + 1, -i, str(solved), va="center", size=22, weight="bold", color=INK)
    ax.set_yticks([-i for i in range(len(bars))], [v for v, _ in bars])
    ax.set_xlim(0, brief.TASKS)
    ax.set_xticks([])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return Path(path)


def main(argv=None):
    log, png, name = (argv or sys.argv[1:])[:3]
    print(draw(name, brief.plain(Path(log).read_text(encoding="utf-8", errors="replace")), png))


if __name__ == "__main__":
    main()
