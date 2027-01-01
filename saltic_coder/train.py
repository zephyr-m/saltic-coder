"""Дообучение маленькой модели на Saltic (ZEP-151): Unsloth, QLoRA, бенч до и после, GGUF.

Работает на Kaggle с видеокартой (saltic_coder/kaggle_train.py ставит зависимости и зовёт его):

    python -m saltic_coder.train --data data --out out --compiler <saltic>/bootstrap/saltic --saltic-home <saltic>

Рецепт — из руководства Unsloth по Gemma 4 (unsloth.ai/docs/models/gemma-4/train): FastModel,
шаблон чата gemma-4 без размышлений, loss только по ответам, экспорт save_pretrained_gguf.
Чекпоинт — каждые --save-steps шагов в OUT/checkpoints: оборванный прогон продолжается с него.
--from-lora ПАПКА (ZEP-152) — доучивание готового адаптера: модель грузится вместе с ним, новый
адаптер не создаётся, а учится старый; --skip-bench-before — бенч «до» уже известен.
--grpo-minutes N — вместо готовых ответов самообучение с компилятором (saltic_coder/grpo.py).
"""

# isort: split
# Unsloth — первым: он правит transformers и trl при импорте, иначе обучение без его ускорений.
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only

# isort: split
import argparse
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import TrainerCallback
from transformers.trainer_callback import PrinterCallback
from trl import SFTConfig, SFTTrainer

from saltic_coder import smollm
from saltic_coder.bench import run as bench
from saltic_coder.settings import CONFIG, SEED

# разметка чата: где вопрос, где ответ. У Gemma — шаблон gemma-4 из Unsloth, у остальных баз — свой
# шаблон в формате ChatML; Granite ставит перед ответом пустое размышление (ZEP-429)
GEMMA_TURNS = ("<|turn>user\n", "<|turn>model\n")
CHATML_TURNS = ("<|im_start|>user\n", "<|im_start|>assistant\n<think></think>")
TRAIN, EXAM = CONFIG["train"], CONFIG["bench"]
BATCH, ACCUM = TRAIN["batch"], TRAIN["accum"]
DTYPES = {"bf16": torch.bfloat16, "float16": torch.float16}
STAGES = 6
T0 = time.time()


def stage(n, title, why):
    """Шапка этапа в лог: что делаем и зачем — лог читается как учебник, а не как шум."""
    print(
        f"\n{'═' * 72}\nЭТАП {n}/{STAGES} · {title}  (с начала {(time.time() - T0) / 60:.1f} мин)", flush=True
    )
    print(f"  зачем: {why}\n{'═' * 72}", flush=True)


def note(text):
    print(f"  · {text}", flush=True)


LEGEND = """  как читать строки обучения:
  · loss — насколько модель ошибается, угадывая следующий токен ответа. Падает — учится.
  · eval_loss — то же на отложенных файлах, которых она не видела. Это честная оценка.
  · loss падает, а eval_loss растёт — переобучение: модель зубрит, а не понимает.
  · grad_norm — сила шага; резкие скачки до сотен — обучение может сорваться.
  · learning_rate — размер шага: сначала разгон (warmup), потом плавно вниз (cosine)."""


class StepLog(TrainerCallback):
    """Строка в лог на каждую запись trainer, с подписями; проверка на eval — отдельной строкой.

    Полоса tqdm в лог Kaggle не годится: она перерисовывает строку, и всё слипается в одну."""

    LABELS = (("loss", "loss"), ("grad_norm", "сила шага"), ("learning_rate", "шаг обучения"))

    def __init__(self, where="этап 5/6", what=""):
        self.where, self.what = where, what  # where считает долю на каждой строке заново
        self.best = None

    def on_log(self, args, state, control, logs=None, **_kwargs):  # подпись TrainerCallback
        logs = logs or {}
        done, total = state.global_step, state.max_steps or 1
        head = f"{self.where}{self.what} · шаг {done}/{total} ({done / total:.0%})"
        if "eval_loss" in logs:
            now = logs["eval_loss"]
            trend = (
                ""
                if self.best is None
                else (" ↓ лучше" if now < self.best else " ↑ хуже — следи: переобучение?")
            )
            self.best = now if self.best is None else min(self.best, now)
            print(f"  ✔ ПРОВЕРКА на eval · {head} · eval_loss {now:.4f}{trend}", flush=True)
        elif "loss" in logs:
            parts = [f"{name} {logs[key]:.4g}" for key, name in self.LABELS if key in logs]
            print(f"  {head} · " + " · ".join(parts), flush=True)


def precision():
    """Точность базы из config.toml: BF16, а где карта его не умеет (T4) — запасная, тоже 16 бит."""
    own = torch.cuda.is_bf16_supported(including_emulation=False)
    return DTYPES[CONFIG["model"]["precision" if own else "precision_no_bf16"]]


def is_gemma(tokenizer):
    return "<|turn>" in (tokenizer.chat_template or "")


def turns(tokenizer):
    """(начало вопроса, начало ответа) в разметке этой базы: loss считается только по ответам."""
    if smollm.is_smollm(tokenizer):
        return smollm.TURNS
    return GEMMA_TURNS if is_gemma(tokenizer) else CHATML_TURNS


def prepare_chat(tokenizer, source):
    """Шаблон чата без размышлений: Gemma — из Unsloth, остальные базы — родной, проверенный на разметку."""
    if "gemma" in source.lower():
        return get_chat_template(tokenizer, chat_template="gemma-4")
    if "smollm" in source.lower():
        return smollm.prepare(tokenizer)
    if tokenizer.pad_token == tokenizer.eos_token:  # иначе конец ответа примут за пустое место и не выучат
        tokenizer.pad_token = "<|fim_pad|>"
    text = to_text(tokenizer, [{"role": "user", "content": "А"}, {"role": "assistant", "content": "Б"}])
    if not all(x in text for x in CHATML_TURNS) or not text.endswith(tokenizer.eos_token):
        raise SystemExit(f"незнакомая разметка чата у {source}: {text!r}")
    return tokenizer


def make_generate(model, tokenizer, temperature=EXAM["temperature"], max_new_tokens=EXAM["max_tokens"]):
    """generate(prompt, n) для бенча: n ответов модели на одну задачу."""

    def generate(prompt, n):
        # Gemma ждёт список частей, Granite — строку; enable_thinking=False выключает размышления Granite
        gemma = is_gemma(tokenizer)
        content = [{"type": "text", "text": prompt}] if gemma else prompt
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **({} if gemma else {"enable_thinking": False}),
        ).to("cuda")
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=EXAM["top_p"],
            top_k=EXAM["top_k"],
            num_return_sequences=n,
            use_cache=True,  # без кэша у E2B мусорные логиты (руководство Unsloth)
        )
        return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    return generate


def to_text(tokenizer, messages):
    """Разговор → текст в шаблоне чата."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return text.removeprefix("<bos>") if is_gemma(tokenizer) else text.rstrip("\n")


def dataset(tokenizer, data):
    """train/eval из collect.py → текст в шаблоне чата."""
    ds = load_dataset(
        "json", data_files={"train": str(data / "train.jsonl"), "eval": str(data / "eval.jsonl")}
    )

    def texts(batch):
        return {"text": [to_text(tokenizer, m) for m in batch["messages"]]}

    return ds.map(texts, batched=True, remove_columns=ds["train"].column_names)


def train(model, tokenizer, ds, a):
    ckpt = a.out / "checkpoints"
    steps = math.ceil(len(ds["train"]) / (BATCH * ACCUM) * a.epochs)
    note(f"шагов: {steps} (пример за раз: {BATCH}, копим {ACCUM} → один шаг на {BATCH * ACCUM} примеров)")
    note(f"чекпоинт и проверка на eval — каждые {a.save_steps} шагов")
    resumed = sorted(ckpt.glob("checkpoint-*"))
    if resumed:
        note(f"продолжаю с {resumed[-1].name}")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        args=SFTConfig(
            dataset_text_field="text",
            max_length=a.max_seq,
            per_device_train_batch_size=BATCH,
            gradient_accumulation_steps=ACCUM,
            num_train_epochs=a.epochs,
            learning_rate=a.lr,
            # transformers переименовал warmup_ratio в warmup_steps: долю шагов считаем сами
            warmup_steps=max(1, math.ceil(steps * TRAIN["warmup"])),
            lr_scheduler_type=TRAIN["schedule"],
            max_grad_norm=TRAIN["max_grad_norm"],
            optim=TRAIN["optimizer"],
            weight_decay=TRAIN["weight_decay"],
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=a.save_steps,
            save_strategy="steps",
            save_steps=a.save_steps,
            save_total_limit=2,
            output_dir=str(ckpt),
            seed=SEED,
            report_to="none",
            disable_tqdm=True,  # ход — строками StepLog
        ),
        callbacks=[StepLog()],
    )
    trainer.remove_callback(PrinterCallback)  # без tqdm он печатает сырой словарь — дубль строк StepLog
    # учим только ответы: задача и контекст файла в loss не идут
    user, answer = turns(tokenizer)
    trainer = train_on_responses_only(trainer, instruction_part=user, response_part=answer)
    return trainer.train(resume_from_checkpoint=bool(resumed))


def replay(model, tokenizer, ds_train, a, chunk=0, where="этап 5/6 · разминка", steps=None):
    """Повтор старого (ZEP-162): несколько шагов обычного обучения на готовых примерах между порциями
    самообучения, чтобы модель не уплывала с того, что уже умела. Каждый раз — другие примеры."""
    steps = steps or a.replay_steps
    n = steps * BATCH * ACCUM
    part = ds_train.shuffle(seed=SEED + chunk).select(range(min(n, len(ds_train))))
    note(
        f"{where} · повтор старого: {steps} шагов на {len(part)} готовых примерах, шаг обучения {a.replay_lr}"
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=part,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=a.max_seq,
            per_device_train_batch_size=BATCH,
            gradient_accumulation_steps=ACCUM,
            max_steps=steps,
            learning_rate=a.replay_lr,
            lr_scheduler_type="constant",
            max_grad_norm=TRAIN["max_grad_norm"],
            optim=TRAIN["optimizer"],
            logging_steps=5,
            save_strategy="no",
            output_dir=str(a.out / "replay"),
            seed=SEED,
            report_to="none",
            disable_tqdm=True,
        ),
        callbacks=[StepLog(where, " · повтор старого")],
    )
    trainer.remove_callback(PrinterCallback)
    user, answer = turns(tokenizer)
    trainer = train_on_responses_only(trainer, instruction_part=user, response_part=answer)
    return trainer.train()


def probe(model, tokenizer, a, name):
    """Замер переноса (ZEP-307): 60 нерешённых задач, на которых не учим. Сбой замера обучение не роняет."""
    from saltic_coder import grpo, practice  # noqa: PLC0415

    try:
        tasks, _ = practice.split_probe(practice.load()[1])
        judge, generate = (
            grpo.Judge(a.compiler, a.saltic_home),
            make_generate(model, tokenizer, max_new_tokens=CONFIG["practice"]["probe_max_new"]),
        )
        rows = {}
        with tempfile.TemporaryDirectory() as tmp:
            for i, t in enumerate(tasks, 1):
                answers = generate(
                    grpo.bench.prompt({"prompt": practice.prompt(t)}), CONFIG["practice"]["probe_n"]
                )
                got = [judge.score(x, practice.expected(t), tmp, practice.harness(t)) for x in answers]
                rows[t["id"]] = [sum(g == grpo.REWARD_SOLVED for g in got), sum(g > 0 for g in got), len(got)]
                if i % 10 == 0:
                    note(f"идёт замер «{name}»: задача {i} из {len(tasks)}")
        solved, ok, built, total = (
            sum(r[0] > 0 for r in rows.values()),
            *(sum(r[k] for r in rows.values()) for k in range(3)),
        )
        print(
            f"  замер · {name}: решает {solved} из {len(rows)} незнакомых задач, "
            f"удачных попыток {ok} из {total}, код собрался в {built}",
            flush=True,
        )
        path = a.out / "probe.json"
        past = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        path.write_text(json.dumps(past | {name: rows}, ensure_ascii=False), encoding="utf-8")
    except Exception as e:  # замер — не обучение
        note(f"замер «{name}» не удался: {type(e).__name__} {e}")


def new_lora(model, r):
    stage(3, f"LoRA r={r}", "учим не всю модель, а маленькие добавки к её слоям: быстро и влезает в память")
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=r,
        lora_alpha=r,
        lora_dropout=TRAIN["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )
    model.print_trainable_parameters()
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--saltic-home", type=Path)
    ap.add_argument("--model", default="unsloth/gemma-4-E2B-it")
    ap.add_argument("--max-seq", type=int, default=TRAIN["max_seq"])
    ap.add_argument(
        "--allow-quantization",
        action="store_true",
        default=CONFIG["model"]["quantization"],
        help="сжать модель (4 бита в обучении, форматы кроме BF16) — только с разрешения Зефира",
    )
    ap.add_argument("--lora-r", type=int, default=TRAIN["lora_r"])
    ap.add_argument("--epochs", type=float, default=TRAIN["epochs"])
    ap.add_argument("--lr", type=float, help="по умолчанию — из config.toml, свой для каждого вида обучения")
    ap.add_argument("--save-steps", type=int, default=TRAIN["check_every"])
    ap.add_argument("--bench-n", type=int, default=EXAM["n"])
    ap.add_argument(
        "--quant", default=CONFIG["model"]["gguf"], help="форматы GGUF через запятую: bf16,q8_0,q4_k_m"
    )
    ap.add_argument("--from-lora", type=Path, help="папка готового адаптера: доучиваем его, а не новый")
    ap.add_argument("--skip-bench-before", action="store_true", help="бенч «до» уже есть у прошлого прогона")
    ap.add_argument(
        "--export-only", action="store_true", help="только GGUF из --from-lora: без обучения и бенча"
    )
    ap.add_argument("--grpo-minutes", type=float, default=0, help="самообучение с компилятором, минут")
    ap.add_argument(
        "--practice", action="store_true", help="самообучение на постановках стажировки со скрытыми тестами"
    )
    ap.add_argument(
        "--grpo-generations",
        type=int,
        default=CONFIG["selfstudy"]["generations"],
        help="решений на задачу за шаг",
    )
    ap.add_argument(
        "--grpo-max-new", type=int, default=CONFIG["selfstudy"]["max_new"], help="токенов в решении"
    )
    ap.add_argument(
        "--replay-every",
        type=float,
        default=CONFIG["replay"]["every"],
        help="минут самообучения между повторами старого; 0 — без повтора",
    )
    ap.add_argument(
        "--replay-steps",
        type=int,
        default=CONFIG["replay"]["steps"],
        help="шагов обычного обучения в одном повторе",
    )
    ap.add_argument(
        "--replay-lr",
        type=float,
        default=CONFIG["replay"]["lr"],
        help="шаг обучения повтора (меньше, чем в SFT)",
    )
    ap.add_argument("--gguf-tmp", dest="gguf_tmp", type=Path, default=Path("/kaggle/temp/gguf"))
    a = ap.parse_args(argv)
    if a.lr is None:
        a.lr = CONFIG["selfstudy" if a.grpo_minutes else "continue" if a.from_lora else "train"]["lr"]
    if not a.allow_quantization and a.quant.strip().lower() != "bf16":
        ap.error(f"--quant {a.quant}: сжатие запрещено, нужен --allow-quantization с разрешения Зефира")
    a.out.mkdir(parents=True, exist_ok=True)
    judge = {"saltic_home": a.saltic_home, "n": a.bench_n, "k": a.bench_n}

    source = a.from_lora or a.model
    stage(
        1,
        f"загрузка {source}",
        "базовая модель; в 4 битах — по разрешению"
        if a.allow_quantization
        else "базовая модель в исходном размере, без сжатия",
    )
    gpu = torch.cuda.get_device_properties(0)
    note(f"видеокарта: {gpu.name}, {gpu.total_memory / 2**30:.1f} ГБ; bf16: {torch.cuda.is_bf16_supported()}")
    base_name = a.model
    if a.from_lora:
        base = json.loads((a.from_lora / "adapter_config.json").read_text(encoding="utf-8"))
        note(f"готовый адаптер: базовая модель {base.get('base_model_name_or_path')}, r={base.get('r')}")
        base_name = base.get("base_model_name_or_path") or a.model
    # папка адаптера вместо имени модели: Unsloth сам грузит базовую модель и надевает адаптер
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(source), dtype=precision(), max_seq_length=a.max_seq, load_in_4bit=a.allow_quantization
    )
    # адаптер прошлых прогонов мог запомнить сжатую базу: проверяем, что пришло на самом деле
    if not a.allow_quantization and getattr(model.config, "quantization_config", None):
        raise SystemExit("база загрузилась сжатой, а сжатие запрещено — обучение не начинаю")
    note(
        f"точность базы: {getattr(model.config, 'dtype', None) or model.dtype}, без сжатия: "
        f"{'нет' if a.allow_quantization else 'да'}"
    )
    tokenizer = prepare_chat(tokenizer, base_name)  # без режима размышлений
    note(f"занято памяти видеокарты: {torch.cuda.memory_allocated() / 2**30:.1f} ГБ")

    if a.export_only:
        stage(6, "только сборка GGUF", "адаптер уже обучен — склеиваем его с моделью и пишем в GGUF")
        export_gguf(model, tokenizer, a)
        return

    if a.skip_bench_before:
        stage(2, "бенч до обучения — пропуск", "точка отсчёта уже есть у прошлого прогона")
    else:
        stage(2, "бенч до обучения", "точка отсчёта: что модель умеет на Saltic сейчас")
        note(f"{a.bench_n} ответа на задачу; судья — компилятор Saltic и вывод программы")
        bench(make_generate(model, tokenizer), a.compiler, report=a.out / "bench_before.json", **judge)

    if a.from_lora:
        stage(3, "LoRA — готовый адаптер", "учим дальше те же добавки к слоям, новые не создаём")
        lora = [p for n, p in model.named_parameters() if "lora_" in n]
        for p in lora:
            p.requires_grad_(True)  # адаптер с диска может прийти замороженным — тогда учить нечего
        note(f"слоёв адаптера: {len(lora)}, обучаемых чисел: {sum(p.numel() for p in lora):,}")
        model.print_trainable_parameters()
    else:
        model = new_lora(model, a.lora_r)

    if a.grpo_minutes:
        from saltic_coder import grpo  # noqa: PLC0415 — trl GRPO нужен только самообучению

        stage(4, "задачи для самообучения", "учебные программы: задача и ожидаемый вывод, без готового кода")
        stage(
            5, "самообучение с компилятором", "модель пишет решения, компилятор судит, удачные закрепляются"
        )
        again = None
        if a.replay_every:
            old = dataset(tokenizer, a.data)["train"]
            note(
                f"против забывания: каждые {a.replay_every:g} мин — повтор на готовых примерах ({len(old)} всего)"
            )

            def again(chunk, where):
                return replay(model, tokenizer, old, a, chunk, where)

        if a.practice:
            from saltic_coder import collect, practice  # noqa: PLC0415

            ready = practice.examples(practice.load()[0])
            note(f"разминка: {len(ready)} готовых ответов: эталоны для нерешённых задач и формат стажировки")
            rows = [
                {
                    "messages": [
                        {"role": "user", "content": f"{p}\n\n{collect.ANSWER_HINT}"},
                        {"role": "assistant", "content": collect.fence(s)},
                    ]
                }
                for p, s in ready
            ]
            fresh = Dataset.from_list([{"text": to_text(tokenizer, r["messages"])} for r in rows])
            probe(model, tokenizer, a, "до эталонов")
            replay(
                model,
                tokenizer,
                fresh,
                a,
                steps=max(
                    a.replay_steps, CONFIG["practice"]["warmup_epochs"] * len(fresh) // (BATCH * ACCUM)
                ),
            )
            probe(model, tokenizer, a, "после эталонов")
            if a.replay_every:  # эталоны повторяем вместе со старым
                old = concatenate_datasets([old, fresh])

        stats = grpo.run(model, tokenizer, a, note, replay=again, gemma=is_gemma(tokenizer))
        if a.practice:
            probe(model, tokenizer, a, "после самообучения")
    else:
        stage(4, "данные", "пары «задача → код на Saltic» из твоих репозиториев, в шаблоне чата модели")
        ds = dataset(tokenizer, a.data)
        note(
            f"train: {len(ds['train'])} примеров, eval: {len(ds['eval'])} (eval — файлы, которых нет в train)"
        )
        note("пример (начало):\n" + ds["train"][0]["text"][:600])

        stage(5, "обучение", "модель видит задачу и учится выдавать ответ; loss считается только по ответу")
        print(LEGEND, flush=True)
        stats = train(model, tokenizer, ds, a)
    (a.out / "train_stats.json").write_text(json.dumps(stats.metrics, indent=2), encoding="utf-8")
    note(f"итог обучения: {json.dumps(stats.metrics)}")

    stage(6, "бенч после и сохранение", "сравнить с этапом 2 и выгрузить модель: адаптер и GGUF без сжатия")
    bench(make_generate(model, tokenizer), a.compiler, report=a.out / "bench_after.json", **judge)
    model.save_pretrained(a.out / "lora")
    tokenizer.save_pretrained(a.out / "lora")
    shutil.copy(a.data / "stats.json", a.out / "data_stats.json")
    note("этап 6/6 · бенч закончен, адаптер LoRA сохранён; собираю файл модели GGUF (llama.cpp)")
    # Экспорт пишет 16-битную копию, потом GGUF — ~21 ГБ разом, а в /kaggle/working
    # их 19 (прогон версии 2 упал на этом). Собираем на временном диске, в вывод — только итоговый файл.
    shutil.rmtree(a.out / "checkpoints", ignore_errors=True)  # обучение кончилось, место нужнее
    export_gguf(model, tokenizer, a)


def export_gguf(model, tokenizer, a):
    """GGUF на временном диске → в вывод только итоговые кванты. Нет файла — громкий отказ."""
    quants = [q.strip().lower() for q in a.quant.split(",") if q.strip()]
    # Unsloth принимает и список: f16 собирается один раз, кванты — из него
    model.save_pretrained_gguf(
        str(a.gguf_tmp), tokenizer, quantization_method=quants if len(quants) > 1 else quants[0]
    )
    (a.out / "gguf").mkdir(exist_ok=True)
    # Unsloth дописывает к папке «_gguf» (/kaggle/temp/gguf → gguf_gguf): прогон версии 4 искал
    # только в самой папке и молча потерял файл. Ищем во всех папках с этим началом.
    for d in a.gguf_tmp.parent.glob(f"{a.gguf_tmp.name}*"):
        for f in d.rglob("*.gguf"):
            if any(q in f.name.lower() for q in quants):
                shutil.move(f, a.out / "gguf" / f.name)
    found = sorted((a.out / "gguf").glob("*.gguf"))
    for f in found:
        note(f"{f.name}: {f.stat().st_size / 2**30:.2f} ГБ")
    missing = [q for q in quants if not any(q in f.name.lower() for f in found)]
    if missing:
        raise SystemExit(f"GGUF {', '.join(missing)} не найден рядом с {a.gguf_tmp}")
    if not found:
        raise SystemExit(f"GGUF {a.quant} не найден рядом с {a.gguf_tmp} — в вывод ничего не попало")
    note(f"готово за {(time.time() - T0) / 60:.0f} мин")


if __name__ == "__main__":
    main()
