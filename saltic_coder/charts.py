"""Графики прогона из лога Kaggle: loss и eval_loss при обучении, награда и разброс при самообучении.

    python -m saltic_coder.charts saltic-coder-out/kaggle.log saltic-coder-out/charts/run.png "v0.3"

launch.py зовёт его сам после прогона; картинка уходит в Hugging Face рядом с моделью (charts/)
и в сводку прогона GitHub.
"""

import re
import sys
from pathlib import Path

# подписи из StepLog (train.py) и Clock (grpo.py) → имя на графике
METRICS = {
    "loss": "loss — ошибка на обучающих примерах",
    "eval_loss": "eval_loss — ошибка на отложенных файлах",
    "награда": "награда самообучения (1 решено, 0.2 собралось)",
    "разброс": "разброс решений одной задачи",
    "длина": "длина ответа, токенов",
}
STEP = re.compile(r"шаг (\d+)")
VALUE = re.compile(r"(eval_loss|loss|награда|разброс|длина) ([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse(text):
    """{метрика: [(шаг, значение), …]} из строк лога; повторы строк (лог перечитывается) — один раз."""
    series = {}
    for line in dict.fromkeys(text.replace("\\n", "\n").splitlines()):
        step = STEP.search(line)
        if not step:
            continue
        for name, value in VALUE.findall(line):
            point = (int(step.group(1)), float(value))
            if point not in series.setdefault(name, []):
                series[name].append(point)
    return {k: sorted(v) for k, v in series.items()}


def draw(series, path, title):
    """Один PNG: по панели на метрику. Нечего рисовать — None."""
    names = [m for m in METRICS if series.get(m)]
    if not names:
        return None
    import matplotlib as mpl  # noqa: PLC0415 — нужен только для картинки

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.6 * len(names)), squeeze=False)
    for ax, name in zip(axes[:, 0], names, strict=True):
        steps, values = zip(*series[name], strict=True)
        if len(steps) < 30:
            ax.plot(steps, values, marker="o", linewidth=1.5)
        else:  # шаги шумят (задачи разные) — тонко сами точки, жирно скользящее среднее: тренд
            ax.plot(steps, values, linewidth=0.6, alpha=0.35)
            w = max(5, len(steps) // 15)
            smooth = [
                sum(values[max(0, i - w + 1) : i + 1]) / len(values[max(0, i - w + 1) : i + 1])
                for i in range(len(values))
            ]
            ax.plot(steps, smooth, linewidth=2.2, label=f"среднее за {w} шагов")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_title(METRICS[name], fontsize=10, loc="left")
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("шаг")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return Path(path)


def main(argv=None):
    log, png, title = (argv or sys.argv[1:])[:3]
    print(draw(parse(Path(log).read_text(encoding="utf-8", errors="replace")), png, title))


if __name__ == "__main__":
    main()
