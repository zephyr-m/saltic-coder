"""Порядок в репозитории модели на Hugging Face: переименовать файлы и положить карточку модели.

    python -m saltic_coder.hub --rename gemma-4-E2B-it.Q4_K_M.gguf=saltic-coder-gemma4-e2b-v0.2.Q4_K_M.gguf \\
        --rename-dir lora=saltic-coder-gemma4-e2b-v0.2-lora --card

Всё одним коммитом: копия под новым именем и удаление старого (в Hugging Face переименование —
это ровно оно). --tag v0.2 ставит тег на голову main до коммита (прошлая версия остаётся
в теге), --delete-prefix убирает её файлы из main. Токен — HF_TOKEN (запись), репозиторий — <пользователь токена>/saltic-coder.
"""

import argparse
import json
import os
import re
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi

from saltic_coder import card
from saltic_coder.launch import HF_REPO

CARD = Path(__file__).resolve().parent / "MODEL_CARD.md"
KIN_CARD = CARD.with_name("MODEL_CARD_KIN.md")  # одна заготовка на все модели, кроме Gemma: {{…}} — отсюда
KIN = {
    "granite-4.2-3b": {
        "NAME": "Granite",
        "BASE_NAME": "IBM Granite 4.2 3B",
        "BASE": "ibm-granite/granite-4.2-3b",
        "SIZE": "7,3 ГБ",
        # без этого шаблон Granite включает размышления, а училась она без них
        "FLAGS": """ \\\n  --chat-template-kwargs '{"enable_thinking":false}'""",
        "rows": {
            "0.1": "проба: обучение с нуля, основа сжата до 4 бит",
            "0.2": "самообучение поверх v0.1, 2,5 часа",
            "full-v0.1": "обучение с нуля, основа без сжатия",
            "full-v0.2": "самообучение поверх full-v0.1, 2,5 часа",
        },
    },
    "smollm3-3b": {
        "NAME": "SmolLM",
        "BASE_NAME": "SmolLM3 3B",
        "BASE": "HuggingFaceTB/SmolLM3-3B",
        "SIZE": "6,2 ГБ",
        "FLAGS": "",
        "rows": {"full-v0.1": "обучение с нуля, основа без сжатия, 610 шагов"},
    },
}


def kin_card(model, links, found, old=""):
    """Карточка соседки Gemma: заготовка + таблица версий из бенчей. Строки, которые дописали прогоны, целы."""
    text = KIN_CARD.read_text(encoding="utf-8")
    for key, value in {"MODEL": model, "LINKS": links, **KIN[model]}.items():
        if key != "rows":
            text = text.replace("{{" + key + "}}", value)
    for v in sorted(found, key=card.order):
        if what := KIN[model]["rows"].get(v):
            text = card.upsert(text, card.row(v, what, card.tally(found[v])))
    return card.refresh(card.keep(text, old), found, model=f"saltic-coder-{model}-", links=links)


def moves(files, renames, dirs):
    """(старое, новое) для каждого файла: точные имена и целые папки."""
    out = [(old, new) for old, new in renames if old in files]
    for old, new in dirs:
        out += [(f, new + f[len(old) :]) for f in files if f.startswith(old + "/")]
    return out


def benches(api, repo, files, local=None):
    """Бенчи версий с Hugging Face (bench/vX.json): версия → содержимое. local — путь в модели → файл здесь."""
    local = local or {}
    return {
        card.unlabel(m.group(1)): json.loads(
            Path(local.get(f) or api.hf_hub_download(repo, f)).read_text(encoding="utf-8")
        )
        for f in files
        if (m := card.BENCH.match(f))
    }


def stale(files, version, tagged, model=card.MODEL):
    """Лишнее в main: всё, кроме BF16 и адаптера версии version. Удаляем, только если файл лежит в теге своей
    версии (tagged: версия → файлы тега). BF16 ещё нет или в main есть версия новее — не трогаем ничего.
    model — начало имён файлов модели."""
    ours = re.compile(rf"^{re.escape(model)}((?:full-)?v[^/]+?)(-lora/.+|\.[A-Za-z0-9_]+\.gguf)$")
    number = lambda v: card.order(v)[:2]  # noqa: E731
    found = {
        f: (card.unlabel(m.group(1)), m.group(2))
        for f in files
        if (m := ours.match(f)) and re.match(r"(full-)?v\d", m.group(1))
    }
    if (version, ".BF16.gguf") not in found.values() or any(
        number(v) > number(version) for v, _ in found.values()
    ):
        return []
    return [
        f
        for f, (v, tail) in found.items()
        if not (v == version and (tail == ".BF16.gguf" or tail.startswith("-lora/"))) and f in tagged(v)
    ]


def tidy(api, repo, version, model=card.MODEL):
    """В main — только последняя версия, прошлые — в тегах (ZEP-198). Зовёт каждая выгрузка."""
    tags = {t.name for t in api.list_repo_refs(repo).tags}
    cache = {}

    def tagged(v):
        if v not in cache:
            tag = card.label(v)
            cache[v] = set(api.list_repo_files(repo, revision=tag)) if tag in tags else set()
        return cache[v]

    gone = stale(api.list_repo_files(repo), version, tagged, model)
    if gone:
        api.create_commit(
            repo,
            operations=[CommitOperationDelete(path_in_repo=f) for f in gone],
            commit_message=f"В main только {card.label(version)}, прошлые версии — в тегах",
        )
    print(f"Hugging Face: убрано из main (осталось в тегах): {', '.join(gone) or 'ничего'}", flush=True)
    return gone


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rename", action="append", default=[], metavar="СТАРОЕ=НОВОЕ")
    ap.add_argument("--rename-dir", action="append", default=[], metavar="СТАРАЯ=НОВАЯ")
    ap.add_argument("--card", action="store_true", help="положить MODEL_CARD.md как README.md")
    ap.add_argument(
        "--upload", action="append", default=[], metavar="ФАЙЛ=ПУТЬ", help="файл репозитория → в модель"
    )
    ap.add_argument("--tag", action="append", default=[], metavar="ТЕГ", help="тег на голову main до коммита")
    ap.add_argument(
        "--delete-prefix",
        action="append",
        default=[],
        metavar="ПРЕФИКС",
        help="убрать из main файлы с префиксом",
    )
    ap.add_argument("--tidy", metavar="ВЕРСИЯ", help="оставить в main только эту версию: BF16 и адаптер")
    ap.add_argument("--kin", choices=sorted(KIN), help="карточка этой модели; с --tidy — и порядок в main")
    ap.add_argument("--open", metavar="МОДЕЛЬ", help="открыть репозиторий модели для всех, больше ничего")
    a = ap.parse_args(argv)
    api = HfApi(token=os.environ["HF_TOKEN"])
    if a.open:
        repo = f"{api.whoami()['name']}/{a.open}"
        api.update_repo_settings(repo, private=False)
        print(f"открыт для всех: https://huggingface.co/{repo}", flush=True)
        return
    if a.kin:
        repo = f"{api.whoami()['name']}/{HF_REPO}-{a.kin}"
        files = api.list_repo_files(repo)
        old = ""
        if "README.md" in files:
            old = Path(api.hf_hub_download(repo, "README.md")).read_text(encoding="utf-8")
        text = kin_card(a.kin, f"https://huggingface.co/{repo}", benches(api, repo, files), old)
        api.upload_file(
            path_or_fileobj=text.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo,
            commit_message="Карточка модели",
        )
        print(f"карточка: https://huggingface.co/{repo}", flush=True)
        if a.tidy:
            tidy(api, repo, a.tidy, f"{HF_REPO}-{a.kin}-")
        return
    repo = f"{api.whoami()['name']}/{HF_REPO}"
    files = api.list_repo_files(repo)
    pairs = moves(files, [r.split("=", 1) for r in a.rename], [r.split("=", 1) for r in a.rename_dir])
    ops = [CommitOperationCopy(src_path_in_repo=old, path_in_repo=new) for old, new in pairs]
    ops += [CommitOperationDelete(path_in_repo=old) for old, _ in pairs]
    for tag in a.tag:
        api.create_tag(repo, tag=tag, exist_ok=True)
        print(f"тег {tag} → https://huggingface.co/{repo}/tree/{tag}", flush=True)
    gone = [f for f in files if any(f.startswith(x) for x in a.delete_prefix)]
    ops += [CommitOperationDelete(path_in_repo=f) for f in gone]
    for f in gone:
        print(f"убираю из main: {f}", flush=True)
    for pair in a.upload:
        local, remote = pair.split("=", 1)
        ops.append(CommitOperationAdd(path_in_repo=remote, path_or_fileobj=local))
    if a.card:  # строки версий, которые дописали прогоны (ZEP-192), не теряем
        text = CARD.read_text(encoding="utf-8")
        if "README.md" in files:
            text = card.keep(text, Path(api.hf_hub_download(repo, "README.md")).read_text(encoding="utf-8"))
        local = {r: p for p, r in (x.split("=", 1) for x in a.upload)}
        text = card.refresh(text, benches(api, repo, [*files, *local], local))
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=text.encode("utf-8")))
    for old, new in pairs:
        print(f"{old} → {new}", flush=True)
    if a.tidy:
        tidy(api, repo, a.tidy)
    if not ops:
        print(f"{repo}: менять нечего; файлы: {files}", flush=True)
        return
    api.create_commit(repo, operations=ops, commit_message="Порядок в модели: имена, теги версий, карточка")
    print(f"готово: https://huggingface.co/{repo}", flush=True)


if __name__ == "__main__":
    main()
