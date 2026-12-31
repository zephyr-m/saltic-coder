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
LOSS = re.compile(r"этап 5/6 · шаг \d+/\d+ \(\d+%\) · loss ([\d.]+)")
CHECK = re.compile(r"ПРОВЕРКА на eval · этап 5/6 · шаг (\d+)/(\d+) \((\d+)%\) · eval_loss ([\d.]+)")
JUDGE = re.compile(r"решено (\d+)/(\d+) · собралось (\d+)/(\d+)")
POOL = re.compile(
    r"стажировка: всегда решает (\d+), иногда (\d+), никогда (\d+), ещё не видела (\d+)"
    r"(?: · научилась с повторов (\d+))?"
)
BATCH = re.compile(r"партия \d+ · задачи (.+?) · решено (\d+)/(\d+)")
BENCH = re.compile(r"^\s*(?:бенч \d+/\d+ · )?([✓✗]) \S+ +pass", re.MULTILINE)
TASKS = 50  # задач в бенче
SAME = 0.005  # ошибка на незнакомых файлах сдвинулась меньше — «почти не изменилась» (ZEP-438)
RECENT = 20  # партий самообучения в средней по свежим
STEPS = ("загрузка модели", "бенч до обучения", "адаптер", "задачи", "обучение", "бенч и файл модели")
LAST = "выкладка на Hugging Face"


def plain(log):
    """Лог текстом: живой — уже текст, итоговый Kaggle отдаёт как JSON со строками в data."""
    if log.lstrip().startswith("[{"):
        try:
            return "".join(r["data"] for r in json.loads(log))
        except (ValueError, KeyError, TypeError):
            return log
    return log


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


def history(log):
    """Ход стажировки по порциям: [(решает 4 из 4, научилась с повторов, доля решённого за порцию)] и
    остаток последней сводки. Выученное больше не дают, поэтому повтор задачи значит, что раньше она не
    давалась; в логах без счёта «научилась» такие задачи видны, когда партия решена целиком."""
    rows, rest, seen, learned, ok, total = [], None, set(), set(), 0, 0
    for line in log.splitlines():
        batch, pool = BATCH.search(line), POOL.search(line)
        if batch:
            ids = {x.split()[0] for x in batch.group(1).split(", ")}
            solved, n = int(batch.group(2)), int(batch.group(3))
            learned |= ids & seen if solved == n else set()
            seen |= ids
            ok, total = ok + solved, total + n
        elif pool:
            always, mixed, never, left, exact = pool.groups()
            rows.append((int(always), int(exact or len(learned)), ok / total if total else 0))
            rest = f"иногда {mixed}, никогда {never}, ещё не видела {left}"
            ok = total = 0
    return rows, rest


def growth(log):
    """Рост по порциям — столбиками для живого сообщения."""
    rows, rest = history(log)
    if not rows:
        return []
    top, lines, was = max(1, *(r[0] for r in rows)), ["📈 решает 4 из 4, по порциям:"], 0
    for i, (always, _, _) in enumerate(rows, 1):
        lines.append(f"{i}. {'▓' * max(1, round(always / top * 10))} {always} (+{always - was})")
        was = always
    lines.append("🎓 раньше не давались, теперь 4 из 4: " + " → ".join(str(r[1]) for r in rows))
    lines.append("решено за порцию: " + " → ".join(f"{r[2]:.0%}" for r in rows))
    return [*lines, f"остальные: {rest}"]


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
        if step and BENCH.search(part, step.end()):  # заголовок этапа 6 потерялся в живом потоке
            n, part = 6, part[step.end() :]
    if n == 5:
        return (n, int(step.group(3)) / 100, f"шаг {step.group(1)}/{step.group(2)}") if step else (n, 0, "")
    if n == 6 and "готово за" in part:
        return n, 1, "файл модели собран"
    if n == 6 and "адаптер LoRA сохранён" in part:
        return n, None, "бенч закончен, собирает файл модели"
    if n in (2, 6):
        marks = BENCH.findall(part)
        return n, len(marks) / TASKS, f"бенч: задача {len(marks)}/{TASKS}, решено {marks.count('✓')}"
    return n, None, ""


def number(x, digits=2):
    return f"{float(x):.{digits}f}".replace(".", ",")


def checkup(log):
    """Обычное обучение, последняя проверка на незнакомых файлах → (сколько их было, текст); нет — (0, "")."""
    checks = list(CHECK.finditer(log))
    if not checks:
        return 0, ""
    step, total, share, now = checks[-1].groups()
    lines = [f"Этап 5 из {len(STEPS)}: обучение, {share}%, шаг {step} из {total}"]
    if losses := LOSS.findall(log[: checks[-1].start()]):
        recent = [float(x) for x in losses[-5:]]  # одна запись прыгает, средняя по пяти — нет
        first = f", в начале была {number(losses[0])}" if len(losses) > 1 else ""
        lines.append(f"Ошибка на обучении: {number(sum(recent) / len(recent))}{first}")
    if len(checks) == 1:
        was = "первая проверка"
    else:
        past = checks[-2].group(4)
        shift = float(now) - float(past)
        way = "стало лучше" if shift < 0 else "стало хуже, возможно, начала зубрить"
        was = f"было {number(past, 3)}, {'почти не изменилась' if abs(shift) < SAME else way}"
    lines.append(f"Ошибка на незнакомых файлах: {number(now, 3)}, {was}")
    lines.append(f"Дальше: {STEPS[5]}, потом {LAST}")
    return len(checks), "\n".join(lines)


def exam(log):
    """Бенч после обучения закончен → текст с баллами; ещё идёт — "". Файл модели не ждём (ZEP-438).
    Живой поток теряет куски лога, поэтому конец обучения — и заголовок этапа, и последний шаг."""
    marks = [m for m in (last(STAGE, log), last(SFT, log)) if m]
    stage = last(STAGE, log)
    if not marks or (stage and int(stage.group(1)) < 5):
        return ""
    part, found = log[max(m.end() for m in marks) :], {}
    for m in re.finditer(r'\{\s*"tasks": \d+', part):
        try:
            block = json.JSONDecoder().raw_decode(part[m.start() :])[0]
        except ValueError:  # сводка ещё пишется или порвана потоком — баллы придут с итогом
            continue
        found = block if "by_rung" in block else found
    if not found:
        return ""
    easy, hard = (found["by_rung"].get(k, {"solved": 0, "tasks": 0}) for k in "12")
    return (
        f"Бенч закончен: решено {found['solved']} из {found['tasks']}\n"
        f"Лёгкие задачи: {easy['solved']} из {easy['tasks']}, сложные: {hard['solved']} из {hard['tasks']}\n"
        f"С первой попытки решает {found['pass@1']:.0%}, код собирается в {found['compile_rate']:.0%} попыток\n"
        f"Дальше: файл модели, потом {LAST}"
    )


def render(title, status, log, now=None):
    """Сводка для задачи GitHub: весь путь прогона списком и место, где он сейчас."""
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
    if n >= 5:  # и на бенче: рост за всё обучение остаётся на виду
        lines += growth(log.replace("\\n", "\n"))
    clock = time.strftime("%H:%M", time.gmtime((time.time() if now is None else now) + ZONE))
    return "\n".join([*lines, f"обновлено в {clock}"])
