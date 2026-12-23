"""Карточка модели на Hugging Face: строки таблицы «Версии» и проверка файлов (ZEP-192).

Прогон сам дописывает строку своей версии в таблицу «Версии» README на Hugging Face;
`hub --card` кладёт карточку из репозитория, но авто-строки, которых в ней нет, сохраняет.
"""

import re

HEADING = "## Версии"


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
    return f"| v{version} | {what} | {solved} | {passed} | {pct(s['compile_rate'])} |"


def expected(name, train_args):
    """Что обязано лечь в main после прогона: форматы GGUF (по умолчанию BF16), у обучения ещё адаптер."""
    m = re.search(r"--quant\s+(\S+)", train_args)
    models = [f"{name}.{q.upper()}.gguf" for q in (m.group(1) if m else "bf16").split(",")]
    return models if "--export-only" in train_args else [f"{name}-lora/adapter_model.safetensors", *models]


def missing(files, want):
    """Ожидаемые файлы, которых нет на Hugging Face (имена квантов — без учёта регистра)."""
    have = {f.lower() for f in files}
    return [w for w in want if w.lower() not in have]
