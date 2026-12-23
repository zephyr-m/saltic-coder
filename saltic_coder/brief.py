"""Ход прогона для Телеграма (ZEP-193): из лога Kaggle — короткая сводка: этап, процент, сколько осталось.

Одно сообщение на прогон, launch.Progress правит его раз в минуту; итог приходит отдельным сообщением.
"""

import json
import re
import time

ZONE = 5 * 3600  # время в сообщении — казахстанское, UTC+5
STAGE = re.compile(r"ЭТАП (\d+)/(\d+) · (.+?)\s+\(с начала")
PLAN = re.compile(r"порция (\d+)/(\d+) самообучения: (\d+) мин")
GRPO = re.compile(r"шаг (\d+) · осталось ~(\d+) мин")
SFT = re.compile(r"шаг (\d+)/(\d+) \((\d+)%\) · осталось ~(\d+) мин")
JUDGE = re.compile(r"решено (\d+)/(\d+) · собралось (\d+)/(\d+)")
MINUTES = re.compile(r"· время: (\d+) мин; бенч")
RECENT = 20  # партий самообучения в средней по свежим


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
    """Самообучение: процент всего этапа, а не порции — счётчик шагов в каждой порции свой."""
    total = last(MINUTES, part)
    if not total:
        return []
    total = int(total.group(1))
    portion = last(PLAN, part)
    now = part[portion.end() :] if portion else part
    size = int(portion.group(3)) if portion else total
    before = sum(int(m.group(3)) for m in list(PLAN.finditer(part))[:-1])
    replay = now.rfind("повтор старого:")
    step = last(GRPO, now)
    done = before + (size if replay >= 0 else size - int(step.group(2)) if step else 0)
    lines = [bar(done / total)]
    where = f"порция {portion.group(1)}/{portion.group(2)}" if portion else ""
    if replay >= 0:
        where += ", повторяет старое"
    elif step:
        where += f", шаг {step.group(1)}"
    lines += [where.strip(", "), f"до конца этапа ~{max(0, total - done)} мин"]
    judged = JUDGE.findall(part)[-RECENT:]
    if judged:
        ok, n, built, _ = (sum(int(j[k]) for j in judged) for k in range(4))
        lines.append(f"последние {len(judged)} партий: решено {ok / n:.0%}, собралось {built / n:.0%}")
    return [x for x in lines if x]


def render(title, status, log, minutes, now=None):
    """Текст сообщения. minutes — сколько идёт прогон."""
    log = log.replace("\\n", "\n")
    lines = [f"🐣 {title}"]
    stage = last(STAGE, log)
    if stage:
        lines.append(f"этап {stage.group(1)}/{stage.group(2)}: {stage.group(3)}")
        part = log[stage.end() :]
        step = last(SFT, part)
        if MINUTES.search(part):
            lines += selflearn(part)
        elif step:
            lines += [
                bar(int(step.group(3)) / 100),
                f"шаг {step.group(1)}/{step.group(2)}",
                f"до конца этапа ~{step.group(4)} мин",
            ]
    elif "▶" in log:
        lines.append("подготовка: " + log.rsplit("▶", 1)[1].splitlines()[0].strip())
    else:
        lines.append("⏳ ждёт очереди на Kaggle" if "queued" in status else "⏳ запускается")
    clock = time.strftime("%H:%M", time.gmtime((time.time() if now is None else now) + ZONE))
    spent = f"{int(minutes // 60)} ч {int(minutes % 60)} мин" if minutes >= 60 else f"{int(minutes)} мин"
    return "\n".join([*lines, f"⏱ идёт {spent}, обновлено в {clock}"])
