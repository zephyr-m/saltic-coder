"""Во сколько токенов ложится Saltic у разных моделей — первый фильтр баз перед ареной (ZEP-165).

    python tools/tokens.py                       # базы по умолчанию
    python tools/tokens.py Qwen/Qwen3-4B unsloth/gemma-4-E2B-it

Берёт только tokenizer.json с Hugging Face (пара МБ, без весов и видеокарты) и прогоняет через него
все учебные программы saltic_coder/programs/*.saltic. Меньше токенов — язык модели «роднее»:
короче контекст, меньше шагов генерации. Ключевые слова в один токен — модель знает их целиком.

Первый замер 22.12 (205 программ, 98 840 символов): лучше всех Phi-4-mini и gpt-oss (3,27 симв/токен),
Qwen3 — 3,09, Gemma 4 — 2,82 (режет точку отдельно: `io.show(` = 4 токена против 3).
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = ROOT / "saltic_coder" / "programs"
DEFAULT = [
    "unsloth/gemma-4-E2B-it",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "microsoft/Phi-4-mini-instruct",
    "unsloth/Llama-3.2-1B-Instruct",
    "ibm-granite/granite-4.0-micro",
    "deepseek-ai/DeepSeek-V3",
]
WORDS = [
    "drum",
    "beat",
    "always",
    "leave",
    "rescue",
    "become",
    "io.show(",
    "@count",
    "out none",
    "use core.group",
]


def count(model, texts):
    """(токенов на всех программах, токенов на каждое ключевое слово) для одной модели."""
    tok = Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))
    total = sum(len(tok.encode(t, add_special_tokens=False).ids) for t in texts)
    words = {w: len(tok.encode(" " + w, add_special_tokens=False).ids) for w in WORDS}
    return total, words


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="*", default=DEFAULT, help="репозитории Hugging Face")
    ap.add_argument("--programs", type=Path, default=PROGRAMS)
    a = ap.parse_args(argv)
    texts = [p.read_text(encoding="utf-8") for p in sorted(a.programs.glob("*.saltic"))]
    chars = sum(len(t) for t in texts)
    print(f"{len(texts)} программ, {chars} символов\n")
    rows = []
    for m in a.models:
        try:
            rows.append((m, *count(m, texts)))
        except Exception as e:  # закрытая модель, нет tokenizer.json, сеть
            print(f"пропускаю {m}: {type(e).__name__}: {e}", file=sys.stderr)
    for m, total, words in sorted(rows, key=lambda r: r[1]):
        print(f"{total:7d} токенов  {chars / total:4.2f} симв/токен  {m}")
        print("         " + "  ".join(f"{w}={n}" for w, n in words.items()))


if __name__ == "__main__":
    main()
