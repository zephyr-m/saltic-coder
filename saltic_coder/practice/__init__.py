"""Стажировка (ZEP-160): условие и подпись навыка, тесты модель не видит.

Модель пишет навык, судья дописывает program(), который вызывает его на всех тестах, и сверяет вывод.
Свою program() модель пишет по привычке — судья её убирает, а не наказывает за неё.
"""

import collections
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADER = re.compile(r"(?:[ \t]*(?:--[^\n]*)?\n)*")
PROGRAM = re.compile(r"^program\s*\(.*?^\}[ \t]*\n?", re.MULTILINE | re.DOTALL)


def load():
    """(с решениями — для разминки, без решений — для самообучения)."""
    rows = [json.loads(x) for p in sorted(HERE.glob("block*.jsonl")) for x in p.open(encoding="utf-8")]
    # эталоны (ZEP-307): решения к задачам, которые модель не решила ни разу; проверены скрытыми тестами
    etalons = {r["id"]: r for r in map(json.loads, (HERE / "etalons.jsonl").open(encoding="utf-8"))}
    # wait — решению нужны функции, которых ещё нет в выпуске Saltic на Kaggle
    rows = [r | etalons.get(r["id"], {}) for r in rows if "wait" not in r]
    return [r for r in rows if "solution" in r], [r for r in rows if "solution" not in r]


def prompt(row):
    return (
        f"Напиши на Saltic навык `skill {row['signature']}`. {row['task']}\n\n"
        "Навык возвращает ответ через out. Программа program() не нужна: её допишет проверка."
    )


def expected(row):
    return "\n".join(t["expected"] for t in row["tests"])


def harness(row):
    name, lines = row["signature"].split("(")[0], ["", "program() {"]
    for i, t in enumerate(row["tests"]):
        lines += [f"    @r{i} = {name}({', '.join(t['args'])})", f'    io.show("{{r{i}}}")']
    return "\n".join([*lines, "    out none", "}", ""])


def program(code, tests):
    """Навык модели → целая программа со скрытыми тестами (tests — то, что вернул harness)."""
    code = PROGRAM.sub("", code)
    if not re.search(r"^use io\b", code, re.MULTILINE):  # печатает только проверка — навыку io не нужен
        top = HEADER.match(code).end()  # комментарий разрешён только до кода, use ставим под ним
        code = (
            f"{code[:top]}use io\n{code[top:]}"
            if code[top:].startswith("use ")
            else f"{code[:top]}use io\n\n{code[top:]}"
        )
    return code + tests


def examples(rows):
    """Готовые ответы для разминки: постановки с решениями и примеры новых функций языка. Примеры с функциями,
    которых ещё нет в выпуске Saltic на Kaggle, ждут в examples_next.jsonl: судья их не соберёт."""
    ready = [json.loads(x) for x in (HERE / "examples.jsonl").open(encoding="utf-8")]
    return [(prompt(r), r["solution"]) for r in rows] + [(r["prompt"], r["solution"]) for r in ready]


def split_probe(tasks):
    """(задачи замера, остальные). Замер (ZEP-307): 60 задач, которых v0.6 не решила ни разу; на них не учим
    никогда, поэтому рост на них — перенос приёмов, а не заученные ответы."""
    ids = set(json.loads((HERE / "probe.json").read_text(encoding="utf-8")))
    return [r for r in tasks if r["id"] in ids], [r for r in tasks if r["id"] not in ids]


def past():
    """Счёт прошлого прогона (launch кладёт его practice.json сюда): продолжаем с того же места."""
    state = HERE / "state.json"
    return json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {}


class Pool:
    """Какие задачи давать дальше (ZEP-196). Решена всеми попытками — выучена, больше не даём. Ни одной —
    откладываем до конца. Решена частью попыток — есть с чем сравнивать, даём снова. Новые — от лёгких."""

    def __init__(self, rows, seed=3407, state=None):
        self.rng = random.Random(seed)
        self.rows = {r["id"]: r for r in rows}
        self.new = [r["id"] for r in sorted(rows, key=lambda r: (r.get("step", 1), self.rng.random()))]
        self.last, self.looks = {}, collections.Counter()
        for i, was in (state or {}).items():
            if i in self.rows:
                self.last[i], self.looks[i] = was["share"], was["looks"]
        self.learned, self.told = [], 0  # раньше не давались, теперь 4 из 4; сколько уже в сводке

    def seen(self, task_id, solved, n):
        """Записать показ. Задача раньше не давалась, а теперь решена всеми попытками — вернуть строку об этом."""
        if task_id in self.rows and n:
            was = self.last.get(task_id)
            self.last[task_id] = solved / n
            self.looks[task_id] += 1
            if was is not None and was < 1 and solved == n:
                self.learned.append(task_id)
                return f"🎓 научилась: {task_id} — было {was * n:.0f}/{n}, стало {n}/{n}, показ {self.looks[task_id]}"
        return None

    def split(self):
        always = [i for i, x in self.last.items() if x == 1]
        never = [i for i, x in self.last.items() if x == 0]
        return always, never, [i for i, x in self.last.items() if 0 < x < 1]

    def pick(self, n):
        _, never, mixed = self.split()
        fresh = [i for i in self.new if i not in self.last]
        self.rng.shuffle(mixed)
        self.rng.shuffle(never)
        got = mixed[: n // 2]
        got += fresh[: n - len(got)]
        got += [i for i in mixed if i not in got][: n - len(got)]
        got += never[: n - len(got)]
        return [self.rows[i] for i in got]

    def report(self):
        always, never, mixed = self.split()
        left = len(self.rows) - len(self.last)
        new, self.told = len(self.learned) - self.told, len(self.learned)
        return (
            f"стажировка: всегда решает {len(always)}, иногда {len(mixed)}, "
            f"никогда {len(never)}, ещё не видела {left} · "
            f"научилась с повторов {len(self.learned)}, за эту порцию {new}"
        )

    def save(self, path):
        body = {i: {"share": x, "looks": self.looks[i]} for i, x in self.last.items()}
        path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
