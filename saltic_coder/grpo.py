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

from saltic_coder import bench, practice
from saltic_coder.settings import CONFIG, SEED

STUDY = CONFIG["selfstudy"]
REWARD_SOLVED, REWARD_BUILT = STUDY["reward_solved"], STUDY["reward_built"]
PORTION = STUDY["portion"]  # задач стажировки на порцию: за 20 минут T4 проходит около 130
REPAIRS_PER_KIND = STUDY[
    "repairs_per_kind"
]  # починок одного вида: «забытый use» простой, им не забивать набор

LEGEND = """  как читать строки самообучения:
  · решено / собралось — сколько из решений этого шага прошли компилятор и дали верный вывод.
  · награда — средняя по шагу: 1 решено, 0.2 только собралось, 0 не собралось. Растёт — учится.
  · разброс — насколько решения одной задачи разные; ноль — все одинаковые, учиться не на чем.
  · длина — сколько токенов в ответе; резко растёт — модель начинает болтать.
  · сила шага, шаг обучения — как в обычном обучении."""


def repairs_sample(path, per_kind=REPAIRS_PER_KIND, seed=SEED):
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


def plain_prompts(ds):
    """Granite и другие базы ждут вопрос строкой, а не списком частей, как Gemma (ZEP-429)."""

    def flat(row):
        return {
            "prompt": [{"role": m["role"], "content": m["content"][0]["text"]} for m in row["prompt"]],
        }

    return Dataset.from_list([row | flat(row) for row in ds])


def practice_dataset(rows):
    """Постановки стажировки → подсказки для GRPO; tests — скрытая от модели программа проверки."""
    return Dataset.from_list(
        [
            {
                "prompt": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": bench.prompt({"prompt": practice.prompt(r)})}],
                    }
                ],
                "expected": practice.expected(r),
                "task_id": r["id"],
                "tests": practice.harness(r),
            }
            for r in rows
        ]
    )


class Where:
    """Где мы сейчас — для каждой строки лога: доля всего этапа и доля порции. Сколько порций выйдет,
    заранее не известно (повтор старого тоже ест время этапа), поэтому итог порций не обещаем."""

    def __init__(self, minutes):
        self.start, self.total = time.time(), minutes * 60
        self.portion, self.begun, self.size = 0, self.start, self.total

    def next(self, minutes):
        self.portion, self.begun, self.size = self.portion + 1, time.time(), minutes * 60

    def __str__(self):
        now = time.time()
        stage, part = (min(1, (now - t) / n) for t, n in ((self.start, self.total), (self.begun, self.size)))
        return f"этап 5/6: {stage:.0%} · порция {self.portion}: {part:.0%}"


class Judge:
    """Награда GRPO: собрать и запустить каждое решение; счётчики шага — в лог."""

    __name__ = "saltic_compiler"  # trl подписывает награду именем функции

    def __init__(self, compiler, saltic_home, log=print, pool=None, where=None):
        self.compiler, self.saltic_home, self.log = compiler, saltic_home, log
        self.pool = pool  # стажировка: сюда счёт по задачам для фильтра (ZEP-196)
        self.where = where
        self.step = 0

    def score(self, text, expected, workdir, tests=""):
        code = bench.extract_code(text)
        if tests:
            code = practice.program(code, tests)
        built, passed, _ = bench.judge(code, expected, self.compiler, workdir, saltic_home=self.saltic_home)
        return REWARD_SOLVED if passed else (REWARD_BUILT if built else 0.0)

    def __call__(self, prompts, completions, expected, task_id=None, tests=None, **_kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        with tempfile.TemporaryDirectory() as tmp:
            hidden = tests or [""] * len(texts)
            rewards = [self.score(t, e, tmp, h) for t, e, h in zip(texts, expected, hidden, strict=True)]
        self.step += 1
        solved = sum(r == REWARD_SOLVED for r in rewards)
        built = sum(r > 0 for r in rewards)
        ids = sorted(set(task_id or []))
        each, news = {}, []
        for i in ids:
            mine = [r == REWARD_SOLVED for r, t in zip(rewards, task_id, strict=True) if t == i]
            each[i] = f"{i} {sum(mine)}/{len(mine)}"
            news.append(self.pool.seen(i, sum(mine), len(mine)) if self.pool else None)
        self.log(
            f"  {f'{self.where} · ' if self.where else ''}⚖ судья · партия {self.step} · задачи {', '.join(each.values())} · "
            f"решено {solved}/{len(rewards)} · собралось {built}/{len(rewards)}"
        )
        for line in filter(None, news):
            self.log(f"  {f'{self.where} · ' if self.where else ''}{line}")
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

    def __init__(self, minutes, where):
        self.end = time.time() + minutes * 60
        self.where = where

    def on_step_end(self, args, state, control, **_kwargs):  # подпись TrainerCallback
        if time.time() > self.end:
            print(f"  ⏱ {self.where} · порция закончена", flush=True)
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **_kwargs):  # подпись TrainerCallback
        logs = logs or {}
        parts = [f"{name} {logs[key]:.4g}" for key, name in self.LABELS if key in logs]
        if parts:
            print(f"  {self.where} · шаг {state.global_step} · " + " · ".join(parts), flush=True)


def config(a, out, gemma=True):
    """GRPOConfig из того, что эта версия trl умеет: имена полей между версиями меняются."""
    want = {
        "learning_rate": a.lr,
        "per_device_train_batch_size": a.grpo_generations,
        "gradient_accumulation_steps": STUDY["accum"],
        "num_generations": a.grpo_generations,
        "max_prompt_length": STUDY["max_prompt"],
        "max_completion_length": a.grpo_max_new,
        "max_steps": 100_000,  # останавливает Clock
        "temperature": STUDY["temperature"],
        "beta": STUDY["beta"],  # без эталонной модели: экономит память T4
        "lr_scheduler_type": STUDY["schedule"],
        "max_grad_norm": CONFIG["train"]["max_grad_norm"],
        "optim": CONFIG["train"]["optimizer"],
        "logging_steps": 1,
        "save_strategy": "no",
        "output_dir": str(out),
        "report_to": "none",
        "disable_tqdm": True,
        "seed": SEED,
        # T4 не умеет bf16, а новые trl включают его по умолчанию; считаем в fp32, как обычное обучение
        "bf16": False,
        "fp16": False,
    }
    known = set(inspect.signature(GRPOConfig.__init__).parameters)
    if not gemma:  # без размышлений, как в обычном обучении и бенче
        if "chat_template_kwargs" not in known:
            raise SystemExit("эта версия trl не умеет выключать размышления (chat_template_kwargs)")
        want["chat_template_kwargs"] = {"enable_thinking": False}
    dropped = sorted(set(want) - known)
    if dropped:
        print(f"  · этой версии trl не нужны: {', '.join(dropped)}", flush=True)
    return GRPOConfig(**{k: v for k, v in want.items() if k in known})


def chunks(total, every):
    """Порции самообучения в минутах: total, порезанный по every (0 — одной порцией)."""
    if not every or every >= total:
        return [total]
    out = [every] * int(total // every)
    if total - sum(out) > 0.5:
        out.append(round(total - sum(out), 2))
    return out


def run(model, tokenizer, a, note=print, replay=None, gemma=True):
    """Самообучение порциями; между порциями replay(номер) — повтор старого (ZEP-162).
    Время повтора входит в общий бюджет --grpo-minutes."""
    pool = None
    if getattr(a, "practice", False):
        pool = practice.Pool(practice.split_probe(practice.load()[1])[1], state=practice.past())
        total = len(pool.rows)
        note(
            f"счёт прошлого прогона: {pool.report().removeprefix('стажировка: ')}"
            if pool.last
            else "счёта прошлого прогона нет: всё с начала"
        )
        note("стажировка: условие по-русски, тесты скрыты; сначала лёгкие, выученное больше не даём")
    else:
        ds = tasks_dataset()
        if not gemma:
            ds = plain_prompts(ds)
        total = len(ds)
        fixes = sum("~" in i for i in ds["task_id"])
        note(f"из них починок по настоящей ошибке компилятора: {fixes}")
    note(f"задач: {total}; на каждую {a.grpo_generations} решения, до {a.grpo_max_new} токенов")
    note(f"время: {a.grpo_minutes:g} мин; бенч сюда не входит — он проверит итог честно")
    print(LEGEND, flush=True)
    end = time.time() + a.grpo_minutes * 60
    plan = chunks(a.grpo_minutes, getattr(a, "replay_every", 0) if replay else 0)
    if len(plan) > 1:
        note(
            f"порции самообучения по {plan[0]:g} мин, между ними повтор старого; сколько успеет за время этапа"
        )
    where = Where(a.grpo_minutes)
    judge, stats = Judge(a.compiler, a.saltic_home, pool=pool, where=where), None
    for i, minutes in enumerate(plan):
        left = (end - time.time()) / 60
        if left < 1:
            break
        where.next(min(minutes, left))
        note(f"{where} · начинаю порцию на {min(minutes, left):.0f} мин")
        if pool:
            ds = practice_dataset(pool.pick(PORTION))
            if not gemma:
                ds = plain_prompts(ds)
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[judge],
            args=config(a, a.out / "grpo", gemma),
            train_dataset=ds.shuffle(seed=SEED + i),
            callbacks=[Clock(min(minutes, left), where)],
        )
        trainer.remove_callback(PrinterCallback)  # сырые словари — дубль строк Clock
        stats = trainer.train()
        if pool:
            note(pool.report())
            pool.save(a.out / "practice.json")
        if replay and i < len(plan) - 1 and end - time.time() > 120:
            replay(i, where)
    return stats
