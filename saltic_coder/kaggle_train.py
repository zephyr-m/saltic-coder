"""Ноутбук Kaggle для saltic_coder (ZEP-151): пакет, клон языка, Unsloth, сбор данных, обучение.

Пушит его saltic_coder/launch.py (кнопка: Actions → saltic-coder → Run workflow); пакет
saltic_coder (архивом) и параметры вписываются в копию. Вывод — /kaggle/working/out: lora/, gguf/, бенч до и после,
статистика данных; returncode.txt — код обучения (0 — дошло до конца).
"""

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

PACKAGE = os.environ.get("SALTIC_CODER_PACKAGE", "")  # saltic_coder: tar.gz в base64 от launch
TRAIN_ARGS = os.environ.get("SALTIC_CODER_ARGS", "")  # доп. аргументы saltic_coder.train
COLLECT_ARGS = os.environ.get("SALTIC_CODER_COLLECT", "")  # доп. аргументы saltic_coder.collect
# доучивание (ZEP-152): launch подключает адаптер прошлого прогона набором данных Kaggle
FROM_LORA = os.environ.get("SALTIC_CODER_LORA", "")
LORA_SHA = os.environ.get("SALTIC_CODER_LORA_SHA", "")
LANG = ("saltic", "saltic-soft", "saltic-registry")  # язык и весь код на нём
TEMP, WORK = Path("/kaggle/temp"), Path("/kaggle/working")


def stage(text):
    """Шапка шага подготовки в лог Kaggle (обучение рассказывает о себе само — saltic_coder.train)."""
    print(f"\n▶ {text}", flush=True)


def clone(name, ref=None, depth="1"):
    dst = TEMP / name
    if not dst.is_dir():
        branch = ["--branch", ref] if ref else []
        url = f"https://github.com/zephyr-m/{name}.git"
        subprocess.run(["git", "clone", "-q", "--depth", depth, *branch, url, str(dst)], check=True)
    head = subprocess.run(
        ["git", "-C", str(dst), "log", "-1", "--format=%h %s"], capture_output=True, text=True, check=False
    )
    print(f"  · {name}: {head.stdout.strip()}", flush=True)
    return dst


def find_lora():
    """Папка адаптера среди подключённых наборов данных: Kaggle монтирует их в /kaggle/input,
    но глубину пути менял не раз — ищем по adapter_config.json."""
    hits = sorted(Path("/kaggle/input").rglob("adapter_config.json"))
    if not hits:
        raise SystemExit("адаптер для доучивания не подключён: в /kaggle/input нет adapter_config.json")
    got = hashlib.sha256((hits[0].parent / "adapter_model.safetensors").read_bytes()).hexdigest()
    rank = json.loads(hits[0].read_text(encoding="utf-8")).get("r")
    print(f"  · адаптер: {hits[0].parent}, ранг {rank}, sha256 {got[:12]}", flush=True)
    if LORA_SHA and got != LORA_SHA:
        raise SystemExit(f"подключён не тот адаптер: ждали sha256 {LORA_SHA[:12]}, пришёл {got[:12]}")
    return hits[0].parent


def main():
    TEMP.mkdir(parents=True, exist_ok=True)
    stage(
        "пакет saltic_coder — код обучения; клоны saltic, saltic-soft, saltic-registry — данные и компилятор"
    )
    code_dir = TEMP / "saltic-coder"
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PACKAGE)), mode="r:gz") as tar:
        tar.extractall(code_dir, filter="data")
    print(f"  · saltic_coder: {sum(1 for _ in code_dir.rglob('*'))} файлов", flush=True)
    repos = [clone(name) for name in LANG]
    home = repos[0]
    compiler = home / "bootstrap" / "saltic"
    compiler.resolve().chmod(0o755)
    stage("зависимости: Unsloth (быстрое дообучение), transformers, trl, datasets — минуты 3")
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.run([*pip, "unsloth"], check=True)
    subprocess.run([*pip, "--upgrade", "transformers>=4.56", "trl", "datasets"], check=True)

    # полоски прогресса перерисовывают строку через \r — в логе Kaggle они слипаются в кашу
    quiet = os.environ | {
        "TQDM_DISABLE": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
        "PYTHONUNBUFFERED": "1",
    }

    def step(*args):
        return subprocess.run([sys.executable, "-m", *args], cwd=code_dir, env=quiet, check=False).returncode

    data, out = WORK / "data", WORK / "out"
    stage("самопроверка бенча: эталоны собираются и проходят, мусор не засчитан — иначе судье верить нельзя")
    code = step("saltic_coder.bench", "--self-test", "--compiler", str(compiler), "--saltic-home", str(home))
    stage("сбор данных: весь код на Saltic → пары «задача → код»")
    code = code or step(
        "saltic_coder.collect", "--repos", *map(str, repos), "--out", str(data), *COLLECT_ARGS.split()
    )
    lora = []
    if FROM_LORA:
        stage("доучивание: беру адаптер прошлого прогона, а не учу с нуля")
        lora = ["--from-lora", str(find_lora())]
    if not code:
        stage("обучение: дальше — 6 этапов от saltic_coder.train")
        code = step(
            "saltic_coder.train",
            *(
                "--data",
                str(data),
                "--out",
                str(out),
                "--compiler",
                str(compiler),
                "--saltic-home",
                str(home),
            ),
            *lora,
            *TRAIN_ARGS.split(),
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "returncode.txt").write_text(str(code), encoding="utf-8")
    sys.exit(code)


main()
