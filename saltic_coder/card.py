"""Карточка модели на Hugging Face: строки таблицы «Версии» и проверка файлов (ZEP-192).

Прогон сам дописывает строку своей версии в таблицу «Версии» README на Hugging Face;
`hub --card` кладёт карточку из репозитория, но авто-строки, которых в ней нет, сохраняет.
"""

import re

HEADING = "## Версии"


FULL = "full-v"  # модель училась в полном размере, без сжатия: своя нумерация, full-v0.1, full-v0.2…


def label(version):
    """Имя версии в файлах, тегах и сообщениях: 0.7 → v0.7, full-v0.1 → full-v0.1."""
    return version if version.startswith(FULL) else f"v{version}"


def unlabel(name):
    """Обратно: v0.7 → 0.7, full-v0.1 → full-v0.1."""
    return name if name.startswith(FULL) else name.removeprefix("v")


def _version(row):
    """Имя версии из строки таблицы: «| **v0.3** | …» → «v0.3»."""
    return row.strip().strip("|").split("|")[0].strip().strip("*").strip()


def _table(lines):
    """(начало, конец) строк данных таблицы «Версии»: после шапки и разделителя."""
    try:
        head = lines.index(HEADING)
    except ValueError:
        return None
    start = next((i for i in range(head, len(lines)) if lines[i].startswith("|---")), None)
    if start is None:
        return None
    end = start + 1
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return start + 1, end


def rows(text):
    """Строки данных таблицы «Версии»."""
    lines = text.splitlines()
    span = _table(lines)
    return lines[span[0] : span[1]] if span else []


def upsert(text, row):
    """Строка версии в таблицу «Версии»: та же версия — заменить, новая — наверх (свежие сверху)."""
    lines = text.splitlines()
    span = _table(lines)
    if span is None:
        return text
    start, end = span
    for i in range(start, end):
        if _version(lines[i]) == _version(row):
            lines[i] = row
            break
    else:
        lines.insert(start, row)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def keep(card, hub):
    """Карточка из репозитория + строки с Hugging Face, которых в ней нет (их писали прогоны)."""
    known = {_version(r) for r in rows(card)}
    for r in reversed(rows(hub)):  # каждая встаёт наверх — с конца, чтобы порядок остался
        if _version(r) not in known:
            card = upsert(card, r)
    return card


def row(version, what, s):
    """Строка таблицы по сводке бенча: решено, pass@1, собирается."""
    pct = lambda x: f"{round(100 * x)} %"  # noqa: E731
    solved, passed = f"{s['solved']} / {s['tasks']}", pct(s["pass@1"])
    if first := s.get("by_rung", {}).get("1"):  # ступень 1 — чтобы сравнивать со старыми версиями
        solved = f"{first['solved']} / {first['tasks']} · {solved}"
        passed = f"{pct(first['pass@1'])} · {passed}"
    return f"| {label(version)} | {what} | {solved} | {passed} | {pct(s['compile_rate'])} |"


MODEL = "saltic-coder-gemma4-e2b-"
LINKS = "https://huggingface.co/Zephyr-M/saltic-coder"
BENCH = re.compile(
    r"^bench/((?:full-)?v.+)\.json$"
)  # бенч каждой версии лежит на Hugging Face рядом с моделью


def order(version):
    """Порядок версий: 0.4 < 0.4-r64-sft < 0.5 < 0.10 < full-v0.1: полные новее всех сжатых."""
    number, _, branch = version.removeprefix(FULL).partition("-")
    return version.startswith(FULL), [int(x) for x in number.split(".")], branch


def _auto(text, name, body):
    """Подменить содержимое между метками <!-- auto:name --> и <!-- /auto:name -->; меток нет — не трогаем."""
    return re.sub(
        rf"(<!-- auto:{name} -->\n).*?(<!-- /auto:{name} -->)",
        lambda m: m[1] + body + "\n" + m[2],
        text,
        flags=re.DOTALL,
    )


def slim(bench):
    """Бенч для публикации: только счёт по задачам, без ответов модели."""
    keys = ("id", "rung", "n", "compiled", "passed")
    return {"tasks": [{k: t[k] for k in keys if k in t} for t in bench["tasks"]]}


def tally(bench):
    """Сводка бенча из счёта по задачам — как её печатает прогон: для строки таблицы «Версии»."""

    def part(tasks):
        tries = sum(t["n"] for t in tasks)
        return {
            "tasks": len(tasks),
            "solved": sum(t["passed"] > 0 for t in tasks),
            "pass@1": sum(t["passed"] for t in tasks) / tries,
            "compile_rate": sum(t["compiled"] for t in tasks) / tries,
        }

    tasks = bench["tasks"]
    return part(tasks) | {"by_rung": {"1": part([t for t in tasks if t.get("rung", 1) == 1])}}


def _names(tasks):
    return ", ".join(f"`{t['id'].split('-', 1)[1]}`" for t in tasks) or "таких нет"


def compare(new, old, benches):
    """Сравнение версии new с прошлой old по общим задачам бенча: сводка, что лучше, что хуже."""
    a, b = ({t["id"]: t for t in benches[v]["tasks"]} for v in (new, old))
    both = [i for i in a if i in b]
    line = lambda d: (  # noqa: E731
        sum(d[i]["passed"] > 0 for i in both),
        round(100 * sum(d[i]["passed"] for i in both) / sum(d[i]["n"] for i in both)),
    )
    (s1, p1), (s0, p0) = line(a), line(b)
    moved = lambda sign: ", ".join(  # noqa: E731
        f"`{i.split('-', 1)[1]}` {b[i]['passed']} → {a[i]['passed']}"
        for i in both
        if (a[i]["passed"] - b[i]["passed"]) * sign > 0
    )
    return "\n".join(
        [
            f"**{label(new)} против {label(old)}**, общих задач {len(both)}: решено {s1} (было {s0}), pass@1 {p1} % (было {p0} %).",
            "",
            f"- Лучше (удачных попыток из 4): {moved(1) or 'ничего'}.",
            f"- Хуже: {moved(-1) or 'ничего'}.",
        ]
    )


def refresh(text, benches, model=MODEL, links=LINKS):
    """Автоматические части карточки (ZEP-199) — от самой новой версии с бенчем: имя модели и файлов, команды
    запуска, метаданные, сравнение с прошлой версией, нерешённое. benches: версия → bench_after.json;
    model — начало имён файлов модели, links — её страница: по умолчанию Gemma."""
    if not benches:
        return text
    versions = sorted(benches, key=order)
    new, bench = versions[-1], benches[versions[-1]]
    v = r"(?:full-)?v\d[\w.-]*?"
    text = re.sub(rf"{re.escape(model)}{v}(\.BF16\.gguf|-lora/)", rf"{model}{label(new)}\1", text)
    text = re.sub(rf"(  - name: {re.escape(model)}).+", rf"\g<1>{label(new)}", text)
    first = [t for t in bench["tasks"] if t.get("rung", 1) == 1]
    tries = sum(t["n"] for t in first)
    for metric, value in (
        ("pass@1", sum(t["passed"] for t in first) / tries),
        ("pass@4", sum(t["passed"] > 0 for t in first) / len(first)),
        ("compile_rate", sum(t["compiled"] for t in first) / tries),
    ):
        text = re.sub(rf"(type: {metric}\n\s+value: ).+", rf"\g<1>{100 * value:.1f}", text)
    text = _auto(text, "chart", f"![{label(new)}]({links}/resolve/main/charts/{model}{label(new)}.png)")
    kin = [
        x for x in versions[:-1] if x.startswith(FULL) == new.startswith(FULL)
    ]  # полные — только с полными
    if kin:
        text = _auto(text, "compare", compare(new, kin[-1], benches))
    elif len(versions) > 1:
        text = _auto(text, "compare", f"{label(new)} — первая в полном размере, сравнивать пока не с чем.")
    lines = []
    for rung in sorted({t.get("rung", 1) for t in bench["tasks"]}):
        part = [t for t in bench["tasks"] if t.get("rung", 1) == rung]
        zero = [t for t in part if not t["passed"]]
        share = round(100 * sum(t["passed"] for t in part) / sum(t["n"] for t in part))
        lines.append(
            f"- **Ступень {rung}:** решено {len(part) - len(zero)} из {len(part)}, pass@1 {share} %. "
            f"Не решает: {_names(zero)}."
        )
    text = _auto(text, "unsolved", "\n".join([f"{label(new)}:", "", *lines]))
    past = [_version(r) for r in rows(text)]
    past = [
        p for p in past if re.match(r"(full-)?v\d", p) and p != label(new) and (p != "v0.1" or model != MODEL)
    ]  # у v0.1 Gemma тега нет
    tags = "Прошлые версии — в тегах: " + ", ".join(f"[{p}]({links}/tree/{p})" for p in past) + "."
    return _auto(text, "tags", tags if past else "Прошлых версий пока нет.")


def expected(name, train_args):
    """Что обязано лечь в main после прогона: форматы GGUF (по умолчанию BF16), у обучения ещё адаптер."""
    m = re.search(r"--quant\s+(\S+)", train_args)
    models = [f"{name}.{q.upper()}.gguf" for q in (m.group(1) if m else "bf16").split(",")]
    return models if "--export-only" in train_args else [f"{name}-lora/adapter_model.safetensors", *models]


def missing(files, want):
    """Ожидаемые файлы, которых нет на Hugging Face (имена квантов — без учёта регистра)."""
    have = {f.lower() for f in files}
    return [w for w in want if w.lower() not in have]
