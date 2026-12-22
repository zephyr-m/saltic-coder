"""Самообучение с компилятором под боком (GRPO): модель пишет, компилятор судит, модель учится на своих удачах.

Зовётся из train.py флагом --grpo-minutes N вместо обучения на готовых ответах. Задачи — учебные
программы (programs/tasks.jsonl) и починка (programs/repairs.jsonl: сломанная программа и настоящая
ошибка компилятора — модель учится читать ошибки). На каждую модель пишет несколько решений, каждое собирается
компилятором Saltic и запускается. Награда: вывод совпал — 1, собралось — 0.2, не собралось — 0.
GRPO сравнивает решения одной задачи между собой: лучше среднего — закрепить, хуже — ослабить.
Задачи бенча сюда не попадают: бенч «после» остаётся честной проверкой.
"""

import inspect
import random
import tempfile
import time

from datasets import Dataset
from transformers import TrainerCallback
from transformers.trainer_callback import PrinterCallback
from trl import GRPOConfig, GRPOTrainer

from saltic_coder import bench

REWARD_SOLVED, REWARD_BUILT = 1.0, 0.2
REPAIRS_PER_KIND = 100  # починок одного вида: «забытый use» простой, им не забивать набор

LEGEND = """  как читать строки самообучения:
  · решено / собралось — сколько из решений этого шага прошли компилятор и дали верный вывод.
  · награда — средняя по шагу: 1 решено, 0.2 только собралось, 0 не собралось. Растёт — учится.
  · разброс — насколько решения одной задачи разные; ноль — все одинаковые, учиться не на чем.
  · длина — сколько токенов в ответе; резко растёт — модель начинает болтать.
  · сила шага, шаг обучения — как в обычном обучении."""


def repairs_sample(path, per_kind=REPAIRS_PER_KIND, seed=3407):
    """Починки, не больше per_kind на вид ошибки."""
    if not path.exists():
        return []
    rows = bench.load_tasks(path)
    random.Random(seed).shuffle(rows)
    kept, seen = [], {}
    for r in rows:
        seen[r["mutation"]] = seen.get(r["mutation"], 0) + 1
        if seen[r["mutation"]] <= per_kind:
            kept.append(r)
    return kept


def tasks_dataset(path=bench.PROGRAMS, repairs=bench.PROGRAMS.parent / "repairs.jsonl"):
    """Учебные программы и починки → подсказки для GRPO: вопрос как в бенче и ожидаемый вывод."""
    rows = [
        {
            "prompt": [{"role": "user", "content": [{"type": "text", "text": bench.prompt(t)}]}],
            "expected": t["expected_stdout"],
            "task_id": t["id"],
        }
        for t in bench.load_tasks(path) + repairs_sample(repairs)
    ]
    return Dataset.from_list(rows)


class Judge:
    """Награда GRPO: собрать и запустить каждое решение; счётчики шага — в лог."""

    __name__ = "saltic_compiler"  # trl подписывает награду именем функции

    def __init__(self, compiler, saltic_home, log=print):
        self.compiler, self.saltic_home, self.log = compiler, saltic_home, log
        self.step = 0

    def score(self, text, expected, workdir):
        built, passed, _ = bench.judge(
            bench.extract_code(text), expected, self.compiler, workdir, saltic_home=self.saltic_home
        )
        return REWARD_SOLVED if passed else (REWARD_BUILT if built else 0.0)

    def __call__(self, prompts, completions, expected, task_id=None, **_kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        with tempfile.TemporaryDirectory() as tmp:
            rewards = [self.score(t, e, tmp) for t, e in zip(texts, expected, strict=True)]
        self.step += 1
        solved = sum(r == REWARD_SOLVED for r in rewards)
        built = sum(r > 0 for r in rewards)
        ids = sorted(set(task_id or []))
        self.log(
            f"  ⚖ судья · партия {self.step} · задачи {', '.join(ids)} · "
            f"решено {solved}/{len(rewards)} · собралось {built}/{len(rewards)}"
        )
        return rewards


class Clock(TrainerCallback):
    """Стоп по времени: самообучению дают N минут, а не число шагов."""

    LABELS = (
        ("reward", "награда"),
        ("reward_std", "разброс"),
        ("completions/mean_length", "длина"),
        ("grad_norm", "сила шага"),
        ("learning_rate", "шаг обучения"),
    )

    def __init__(self, minutes):
        self.end = time.time() + minutes * 60
        self.start = time.time()

    def on_step_end(self, args, state, control, **_kwargs):  # подпись TrainerCallback
        if time.time() > self.end:
            print("  ⏱ время самообучения вышло — останавливаюсь и сохраняю", flush=True)
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **_kwargs):  # подпись TrainerCallback
        logs = logs or {}
        left = max(0.0, (self.end - time.time()) / 60)
        parts = [f"{name} {logs[key]:.4g}" for key, name in self.LABELS if key in logs]
        if parts:
            print(f"  шаг {state.global_step} · осталось ~{left:.0f} мин · " + " · ".join(parts), flush=True)


def config(a, out):
    """GRPOConfig из того, что эта версия trl умеет: имена полей между версиями меняются."""
    want = {
        "learning_rate": a.lr,
        "per_device_train_batch_size": a.grpo_generations,
        "gradient_accumulation_steps": 2,
        "num_generations": a.grpo_generations,
        "max_prompt_length": 512,
        "max_completion_length": a.grpo_max_new,
        "max_steps": 100_000,  # останавливает Clock
        "temperature": 1.0,
        "beta": 0.0,  # без эталонной модели: экономит память T4
        "lr_scheduler_type": "constant",
        "optim": "adamw_8bit",
        "logging_steps": 1,
        "save_strategy": "no",
        "output_dir": str(out),
        "report_to": "none",
        "disable_tqdm": True,
        "seed": 3407,
        # T4 не умеет bf16, а новые trl включают его по умолчанию; считаем в fp32, как обычное обучение
        "bf16": False,
        "fp16": False,
    }
    known = set(inspect.signature(GRPOConfig.__init__).parameters)
    dropped = sorted(set(want) - known)
    if dropped:
        print(f"  · этой версии trl не нужны: {', '.join(dropped)}", flush=True)
    return GRPOConfig(**{k: v for k, v in want.items() if k in known})


def run(model, tokenizer, a, note=print):
    ds = tasks_dataset()
    fixes = sum("~" in i for i in ds["task_id"])
    note(f"из них починок по настоящей ошибке компилятора: {fixes}")
    note(f"задач: {len(ds)}; на каждую {a.grpo_generations} решения, до {a.grpo_max_new} токенов")
    note(f"время: {a.grpo_minutes} мин; бенч сюда не входит — он проверит итог честно")
    print(LEGEND, flush=True)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[Judge(a.compiler, a.saltic_home)],
        args=config(a, a.out / "grpo"),
        train_dataset=ds.shuffle(seed=3407),
        callbacks=[Clock(a.grpo_minutes)],
    )
    trainer.remove_callback(PrinterCallback)  # сырые словари — дубль строк Clock
    return trainer.train()
