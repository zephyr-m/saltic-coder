"""Ход прогона для Телеграма (ZEP-193): из лога Kaggle — короткая сводка: где он сейчас на всём пути.

Одно сообщение на прогон, launch.Progress правит его раз в минуту; итог приходит отдельным сообщением.
"""

import json
import re
import time

ZONE = 5 * 3600  # время в сообщении — казахстанское, UTC+5
STAGE = re.compile(r"ЭТАП (\d+)/(\d+) · (.+?)\s+\(с начала")
WHERE = re.compile(r"этап 5/6: (\d+)% · порция (\d+): (\d+)%")
# так писали прогоны до ZEP-193: доля этапа считается из порций и остатка
PLAN = re.compile(r"порция (\d+)/(\d+) самообучения: (\d+) мин")
GRPO = re.compile(r"шаг (\d+) · осталось ~(\d+) мин")
REPLAY = 4  # мин на повтор старого между порциями (замер v0.5: 3–4)
MINUTES = re.compile(r"· время: (\d+)(?:\.\d+)? мин; бенч")
SFT = re.compile(r"шаг (\d+)/(\d+) \((\d+)%\)")
JUDGE = re.compile(r"решено (\d+)/(\d+) · собралось (\d+)/(\d+)")
POOL = re.compile(r"стажировка: (всегда решает .+)")
BENCH = re.compile(r"^\s*(?:бенч \d+/\d+ · )?([✓✗]) \S+ +pass", re.MULTILINE)
TASKS = 50  # задач в бенче
RECENT = 20  # партий самообучения в средней по свежим
STEPS = ("загрузка модели", "бенч до обучения", "адаптер", "задачи", "обучение", "бенч и файл модели")
LAST = "выкладка на Hugging Face"


RUSSIAN = re.compile("[а-яё]", re.IGNORECASE)


def ours(log):
    """Строки, которые пишет само обучение: все они по-русски. Предупреждения и ошибки библиотек Kaggle —
    английские, их не берём. Живой лог — текст, итоговый — JSON со строками в data."""
    if log.lstrip().startswith("[{"):
        try:
            log = "".join(r["data"] for r in json.loads(log))
        except (ValueError, KeyError, TypeError):
            return []
    return [line.rstrip()[:400] for line in log.splitlines() if RUSSIAN.search(line)]


def packs(lines, size=3800):
    """Строки → сообщения не длиннее size знаков (предел Телеграма — 4096)."""
    out = []
    for line in lines:
        if out and len(out[-1]) + len(line) < size:
            out[-1] += "\n" + line
        else:
            out.append(line)
    return out


def bar(share):
    done = round(max(0, min(1, share)) * 10)
    return f"{'▓' * done}{'░' * (10 - done)} {share:.0%}"


def last(pattern, text):
    found = list(pattern.finditer(text))
    return found[-1] if found else None


def selflearn(part):
    """Самообучение → (доля всего этапа, где сейчас)."""
    where = last(WHERE, part)
    replay = part.rfind("повтор старого")
    if where:
        share, portion, inside = (int(x) for x in where.groups())
        again = replay > max(part.rfind("награда"), part.rfind("начинаю порцию"))
        return share / 100, f"порция {portion}, " + ("повторяет старое" if again else f"пройдено {inside}%")
    total, portion = last(MINUTES, part), last(PLAN, part)
    if not total or not portion:
        return 0, "разминка"
    now = part[portion.end() :]
    n, size = int(portion.group(1)), int(portion.group(3))
    before = sum(int(m.group(3)) + REPLAY for m in list(PLAN.finditer(part))[:-1])
    step = last(GRPO, now)
    if "повтор старого:" in now:
        done, what = size, "повторяет старое"
    else:
        done = size - int(step.group(2)) if step else 0
        what = f"пройдено {done / size:.0%}"
    return min(1, (before + done) / int(total.group(1))), f"порция {n}, {what}"


def position(log):
    """Где прогон сейчас: (номер этапа, доля этапа или None, подробность). Этапа ещё нет — номер 0."""
    log = log.replace("\\n", "\n")
    stage = last(STAGE, log)
    if not stage:
        prep = log.rsplit("▶", 1)[1].splitlines()[0].strip() if "▶" in log else ""
        return 0, None, prep
    n, part = int(stage.group(1)), log[stage.end() :]
    if n == 5 and "самообучение" in stage.group(3):
        return n, *selflearn(part)
    if n == 5:
        step = last(SFT, part)
        return (n, int(step.group(3)) / 100, f"шаг {step.group(1)}/{step.group(2)}") if step else (n, 0, "")
    if n == 6 and "готово за" in part:
        return n, 1, "файл модели собран"
    if n == 6 and "адаптер LoRA сохранён" in part:
        return n, None, "бенч закончен, собирает файл модели"
    if n in (2, 6):
        marks = BENCH.findall(part)
        return n, len(marks) / TASKS, f"бенч: задача {len(marks)}/{TASKS}, решено {marks.count('✓')}"
    return n, None, ""


def head(log):
    """Одна строка «где мы» — над каждой пачкой лога."""
    n, share, detail = position(log)
    if not n:
        return "📍 подготовка" + (f": {detail}" if detail else "")
    done = "" if share is None else f", {share:.0%} этапа"
    return f"📍 этап {n}/{len(STEPS)}: {STEPS[n - 1]}{done}" + (f" · {detail}" if detail else "")


def render(title, status, log, now=None):
    """Живое сообщение: весь путь прогона списком и место, где он сейчас."""
    n, share, detail = position(log)
    lines = [f"🐣 {title}"]
    if not n:
        waits = "⏳ ждёт очереди на Kaggle" if "queued" in status else "⏳ запускается"
        lines.append(f"▶️ подготовка: {detail}" if detail else waits)
    for i, name in enumerate(STEPS, 1):
        if i == n:
            lines.append(f"▶️ {i}. {name}" + ("" if share is None else f"\n      {bar(share)}"))
            lines += [f"      {detail}"] if detail else []
        else:
            skipped = i == 2 and "бенч до обучения — пропуск" in log
            lines.append(
                f"{'⏭' if skipped else '✅' if i < n else '⬜'} {i}. {name}{' — пропущен' * skipped}"
            )
    lines.append(f"⬜ {LAST}")
    if n == 5:
        judged = JUDGE.findall(log)[-RECENT:]
        if judged:
            ok, total, built, _ = (sum(int(j[k]) for j in judged) for k in range(4))
            lines.append(
                f"последние {len(judged)} партий: решено {ok / total:.0%}, собралось {built / total:.0%}"
            )
        pool = last(POOL, log)
        lines += [pool.group(1).strip()] if pool else []
    clock = time.strftime("%H:%M", time.gmtime((time.time() if now is None else now) + ZONE))
    return "\n".join([*lines, f"обновлено в {clock}"])
