#!/usr/bin/env python3
"""Собирает notebooks/kaggle_train.ipynb из ячеек ниже. Правишь здесь, потом:
    python scripts/make_notebook.py
"""
import json
from pathlib import Path

CELLS = [
("md", """# Saltic Coder: дообучение Gemma 4 E2B на Saltic (Kaggle)

1. Справа в **Settings**: Accelerator → **GPU T4 x2** (или P100), **Internet → On**.
   Репозиторий saltic-coder приватный: **Add-ons → Secrets** → секрет `GITHUB_TOKEN`
   (токен GitHub с доступом на чтение saltic-coder) и галочка «прикрепить к ноутбуку».
2. **Run All**. Или **Save Version → Save & Run All**: тогда идёт в фоне до конца сессии, а всё из `/kaggle/working` сохраняется в выход версии.
3. Готовое лежит в `/kaggle/working/out`: адаптер LoRA, GGUF `Q4_K_M` под 4 ГБ видеопамяти и отчёты бенча до и после.

Продолжить оборванное обучение: в новой версии **Add Input** → выход прошлой версии, и в ячейке настроек `RESUME = True`."""),

("code", """# ── Настройки ──────────────────────────────────────────────
MODEL          = "unsloth/gemma-4-E2B-it"
MAX_SEQ        = 4096      # длиннее — обрезается; датасет режется по ~10 000 символов
LOAD_IN_4BIT   = True      # QLoRA. На T4 16 ГБ можно False (обычная LoRA, чуть точнее)
LORA_R         = 16
EPOCHS         = 1
LR             = 2e-4
BATCH          = 1
GRAD_ACCUM     = 8
SAVE_STEPS     = 100       # чекпоинт каждые N шагов: сессию убьёт — продолжишь
RESUME         = False
BENCH_BEFORE   = True      # прогнать бенч на чистой модели, чтобы было с чем сравнить
BENCH_N        = 4         # ответов на задачу: pass@1, pass@4 и согласие
REPOS          = ["saltic", "saltic-soft", "saltic-registry"]
QUANT          = "q4_k_m"
WORK           = "/kaggle/working\""""),

("code", """%%capture
!pip install -q unsloth
!pip install -q --upgrade "transformers>=4.56" trl datasets"""),

("code", """import os, subprocess, sys, glob, shutil, json
os.chdir(WORK)
# saltic-coder приватный: токен берётся из секрета Kaggle GITHUB_TOKEN (Add-ons → Secrets)
try:
    from kaggle_secrets import UserSecretsClient
    TOKEN = UserSecretsClient().get_secret("GITHUB_TOKEN")
except Exception:
    TOKEN = ""
for name in ["saltic-coder"] + REPOS:
    if not os.path.exists(name):
        auth = f"{TOKEN}@" if TOKEN else ""
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://{auth}github.com/zephyr-m/{name}"], check=True)
SALTIC_HOME = f"{WORK}/saltic"
os.chmod(f"{SALTIC_HOME}/bootstrap/saltic", 0o755)
os.chmod(os.path.realpath(f"{SALTIC_HOME}/bootstrap/saltic"), 0o755)
sys.path.insert(0, f"{WORK}/saltic-coder/scripts")

# Бенч должен быть зелёным на эталонах: проверка, что компилятор на этой машине живой
subprocess.run([sys.executable, "saltic-coder/scripts/bench.py", "--references", "--saltic-home", SALTIC_HOME], check=True)"""),

("code", """!python saltic-coder/scripts/collect.py --repos {" ".join(REPOS)} --out data
"""),

("code", """from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import torch

model, tokenizer = FastModel.from_pretrained(
    model_name = MODEL, dtype = None, max_seq_length = MAX_SEQ,
    load_in_4bit = LOAD_IN_4BIT, full_finetuning = False,
)
tokenizer = get_chat_template(tokenizer, chat_template = "gemma-4")   # без режима размышлений

def make_generate(model, tokenizer, temperature = 0.7, max_new_tokens = 1024):
    def generate(prompt, n):
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = tokenizer.apply_chat_template(msgs, add_generation_prompt = True, tokenize = True,
                                               return_dict = True, return_tensors = "pt").to("cuda")
        out = model.generate(**inputs, max_new_tokens = max_new_tokens, do_sample = True,
                             temperature = temperature, top_p = 0.95, top_k = 64,
                             num_return_sequences = n, use_cache = True)
        return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens = True)
    return generate

from bench import run as bench
os.makedirs(f"{WORK}/out", exist_ok = True)
if BENCH_BEFORE:
    bench(make_generate(model, tokenizer), SALTIC_HOME, n = BENCH_N, k = BENCH_N,
          report = f"{WORK}/out/bench_before.json")"""),

("code", """model = FastModel.get_peft_model(
    model,
    finetune_vision_layers = False, finetune_language_layers = True,
    finetune_attention_modules = True, finetune_mlp_modules = True,
    r = LORA_R, lora_alpha = LORA_R, lora_dropout = 0, bias = "none",
    use_gradient_checkpointing = "unsloth", random_state = 3407,
)

from datasets import load_dataset
ds = load_dataset("json", data_files = {"train": "data/train.jsonl", "eval": "data/eval.jsonl"})

def to_text(batch):
    return {"text": [tokenizer.apply_chat_template(m, tokenize = False, add_generation_prompt = False)
                     .removeprefix("<bos>") for m in batch["messages"]]}
ds = ds.map(to_text, batched = True, remove_columns = ds["train"].column_names)
print(ds)
print(ds["train"][0]["text"][:600])"""),

("code", """from trl import SFTTrainer, SFTConfig

CKPT = f"{WORK}/checkpoints"
if RESUME and not glob.glob(f"{CKPT}/checkpoint-*"):
    prev = sorted(glob.glob("/kaggle/input/*/checkpoints/checkpoint-*") +
                  glob.glob("/kaggle/input/*/*/checkpoints/checkpoint-*"))
    assert prev, "RESUME = True, но во входах нет чекпоинтов прошлой версии"
    os.makedirs(CKPT, exist_ok = True)
    shutil.copytree(prev[-1], f"{CKPT}/{os.path.basename(prev[-1])}")
    print("продолжаю с", prev[-1])

trainer = SFTTrainer(
    model = model, tokenizer = tokenizer,
    train_dataset = ds["train"], eval_dataset = ds["eval"],
    args = SFTConfig(
        dataset_text_field = "text", max_length = MAX_SEQ,
        per_device_train_batch_size = BATCH, gradient_accumulation_steps = GRAD_ACCUM,
        num_train_epochs = EPOCHS, learning_rate = LR, warmup_ratio = 0.03,
        lr_scheduler_type = "cosine", optim = "adamw_8bit", weight_decay = 0.001,
        logging_steps = 10, eval_strategy = "steps", eval_steps = SAVE_STEPS,
        save_strategy = "steps", save_steps = SAVE_STEPS, save_total_limit = 2,
        output_dir = CKPT, seed = 3407, report_to = "none",
    ),
)
# учим только ответы: промпт (задача и контекст файла) в loss не идёт
trainer = train_on_responses_only(trainer, instruction_part = "<|turn>user\\n",
                                  response_part = "<|turn>model\\n")
stats = trainer.train(resume_from_checkpoint = bool(glob.glob(f"{CKPT}/checkpoint-*")))
print(stats)"""),

("code", """bench(make_generate(model, tokenizer), SALTIC_HOME, n = BENCH_N, k = BENCH_N,
      report = f"{WORK}/out/bench_after.json")"""),

("code", """model.save_pretrained(f"{WORK}/out/lora")
tokenizer.save_pretrained(f"{WORK}/out/lora")
model.save_pretrained_gguf(f"{WORK}/out/gguf", tokenizer, quantization_method = QUANT)
shutil.copy("data/stats.json", f"{WORK}/out/data_stats.json")
for f in sorted(glob.glob(f"{WORK}/out/**/*", recursive = True)):
    if os.path.isfile(f):
        print(f"{os.path.getsize(f) / 2**20:8.1f} МБ  {f}")"""),
]


def main():
    cells = []
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": lines})
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                  "isGpuEnabled": True}}}
    out = Path(__file__).resolve().parent.parent / "notebooks" / "kaggle_train.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
