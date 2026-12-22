"""Порядок в репозитории модели на Hugging Face: переименовать файлы и положить карточку модели.

    python -m saltic_coder.hub --rename gemma-4-E2B-it.Q4_K_M.gguf=saltic-coder-gemma4-e2b-v0.2.Q4_K_M.gguf \\
        --rename-dir lora=saltic-coder-gemma4-e2b-v0.2-lora --card

Всё одним коммитом: копия под новым именем и удаление старого (в Hugging Face переименование —
это ровно оно). --tag v0.2 ставит тег на голову main до коммита (прошлая версия остаётся
в теге), --delete-prefix убирает её файлы из main. Токен — HF_TOKEN (запись), репозиторий — <пользователь токена>/saltic-coder.
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi

from saltic_coder import card
from saltic_coder.launch import HF_REPO

CARD = Path(__file__).resolve().parent / "MODEL_CARD.md"


def moves(files, renames, dirs):
    """(старое, новое) для каждого файла: точные имена и целые папки."""
    out = [(old, new) for old, new in renames if old in files]
    for old, new in dirs:
        out += [(f, new + f[len(old) :]) for f in files if f.startswith(old + "/")]
    return out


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
    a = ap.parse_args(argv)
    api = HfApi(token=os.environ["HF_TOKEN"])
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
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=text.encode("utf-8")))
    for old, new in pairs:
        print(f"{old} → {new}", flush=True)
    if not ops:
        print(f"{repo}: менять нечего; файлы: {files}", flush=True)
        return
    api.create_commit(repo, operations=ops, commit_message="Порядок в модели: имена, теги версий, карточка")
    print(f"готово: https://huggingface.co/{repo}", flush=True)


if __name__ == "__main__":
    main()
