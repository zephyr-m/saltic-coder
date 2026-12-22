"""Задачи на починку: учебная программа с типичной ошибкой модели и настоящим ответом компилятора.

    python -m saltic_coder.repairs --compiler <saltic> [--saltic-home H]   # пишет programs/repairs.jsonl

Ошибки — те, что модель делала на самом деле: `out` вместо `io.show`, переменная без `@`,
диапазон в `drum`, `!=`, лишнее имя у `program`, забытый `use`. Каждая порча проверяется
компилятором: в набор попадает только код, который правда не собирается, вместе с его ошибкой.
Задача модели — прочитать ошибку и вернуть рабочую программу; судья тот же: вывод совпал — 1.
"""

import argparse
import json
import re
import tempfile
from pathlib import Path

from saltic_coder import bench

REPAIRS = bench.HERE / "programs" / "repairs.jsonl"


def _undeclare(code):
    """Первое объявление `@x =` без собачки — «переменная не объявлена»."""
    return re.sub(r"@(\w+) =", r"\1 =", code, count=1)


def _range_drum(code):
    """`drum (N)` → `drum (1..N)`: диапазонов в Saltic нет."""
    return re.sub(r"drum \((\w+)\)", r"drum (1..\1)", code, count=1)


def _not_equal(code):
    """`((a == b) == no)` → `(a != b)`: оператора != в Saltic нет."""
    return re.sub(r"\(\((.+?) == (.+?)\) == no\)", r"(\1 != \2)", code, count=1)


def _named_program(code):
    return code.replace("program() {", "program main() {", 1)


def _no_use(code):
    """Забытый `use io` — имя io неизвестно."""
    return code.replace("use io\n", "", 1)


def _out_show(code):
    """Вывод через `out` вместо `io.show` — главная ошибка v0.1."""
    return re.sub(r'io\.show\(("[^"\n]*"|[^()\n]*)\)', r"out \1", code, count=1)


MUTATIONS = {
    "undeclared": _undeclare,
    "range_drum": _range_drum,
    "not_equal": _not_equal,
    "named_program": _named_program,
    "no_use": _no_use,
    "out_show": _out_show,
}


def clean(error, workdir):
    """Ошибка компилятора без временных путей и трассы самого компилятора: только то, что про код."""
    # судья режет ошибку до 400 знаков — путь может оборваться посередине, поэтому регуляркой
    lines = [line.replace(f"{workdir}/", "") for line in error.splitlines()]
    # обрыв на 400 знаках мог прийтись на сам путь: такую последнюю строку выкидываем
    if lines and "/tmp" in lines[-1]:
        lines.pop()
    return "\n".join(line for line in lines if not line.lstrip().startswith("путь:"))


def prompt(task, broken, error):
    return (
        f"Эта программа на Saltic не собирается. Исправь её.\n\nЗадача: {task['prompt']}\n\n"
        f"Код:\n```saltic\n{broken.strip()}\n```\n\nКомпилятор ответил:\n```\n{error.strip()}\n```"
    )


def build(compiler, saltic_home=None, log=print):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in bench.load_tasks(bench.PROGRAMS):
            code = (bench.HERE.parent / t["solution"]).read_text(encoding="utf-8")
            for name, mutate in MUTATIONS.items():
                broken = mutate(code)
                if broken == code:
                    continue  # порче не за что зацепиться в этой программе
                built, _passed, error = bench.judge(
                    broken, t["expected_stdout"], compiler, tmp, saltic_home=saltic_home
                )
                if built:
                    continue  # собралось — это не ошибка компилятора, а другой ответ; не берём
                rows.append(
                    {
                        "id": f"{t['id']}~{name}",
                        "rung": 0,
                        "prompt": prompt(t, broken, clean(error, tmp)),
                        "expected_stdout": t["expected_stdout"],
                        "solution": t["solution"],
                        "mutation": name,
                    }
                )
    counts = {m: sum(r["mutation"] == m for r in rows) for m in MUTATIONS}
    log(f"задач на починку: {len(rows)} · " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--saltic-home", type=Path)
    ap.add_argument("--out", type=Path, default=REPAIRS)
    a = ap.parse_args(argv)
    rows = build(a.compiler, a.saltic_home)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
