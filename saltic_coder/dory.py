"""Обучение NVIDIA Dory 2.0 на Saltic (дуэль, ZEP-429) — на арендованной карте Vast.ai, зовёт saltic_coder/vast.py.

Отдельно от train.py: Unsloth и transformers Dory не знают, у неё свой класс в NVIDIA NeMo AutoModel.
Данные, разметка чата, бенч и строки лога — те же, что у соперниц, поэтому баллы сравнимы.

Dory — модель с петлёй: средние 24 слоя проходят несколько раз с теми же весами. Учим и проверяем на
двух проходах (совет NVIDIA). Числа обучения — общие с остальными моделями, из config.toml.

Модель всегда в исходном размере BF16, сжатие запрещено. Учится адаптер LoRA.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from saltic_coder.bench import load_tasks, prompt
from saltic_coder.bench import run as bench
from saltic_coder.settings import CONFIG, SEED

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
ANSWER = "<|im_start|>assistant\n<think></think>"  # с этого места ответ: loss считается только по нему
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "z_proj", "out_proj", "up_proj", "down_proj")
TRAIN, EXAM = CONFIG["train"], CONFIG["bench"]
GROUP = TRAIN["batch"] * TRAIN["accum"]  # примеров на один шаг
STAGES = 6
T0 = time.time()


def stage(n, title, why):
    print(
        f"\n{'═' * 72}\nЭТАП {n}/{STAGES} · {title}  (с начала {(time.time() - T0) / 60:.1f} мин)", flush=True
    )
    print(f"  зачем: {why}\n{'═' * 72}", flush=True)


def note(text):
    print(f"  · {text}", flush=True)


def encode(tokenizer, messages, limit):
    """Разговор → (токены, метки): всё до начала ответа помечено -100 и в loss не идёт."""
    text = tokenizer.apply_chat_template(messages, tokenize=False).rstrip("\n")
    head, mark, answer = text.partition(ANSWER)
    if not mark or not answer.endswith("<|im_end|>"):
        raise SystemExit(f"незнакомая разметка чата: {text[:300]!r}")
    asked = tokenizer(head + mark, add_special_tokens=False)["input_ids"]
    said = tokenizer(answer, add_special_tokens=False)["input_ids"]
    ids, labels = (asked + said)[:limit], ([-100] * len(asked) + said)[:limit]
    return (ids, labels) if any(x != -100 for x in labels) else None


def load_rows(tokenizer, path, limit):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in (encode(tokenizer, row["messages"], limit) for row in rows) if r]


def pieces(rows, budget):
    """Примеры одного шага → порции не больше budget токенов вместе с добивкой: чтобы хватило памяти."""
    out = []
    for row in sorted(rows, key=lambda r: len(r[0])):
        if out and len(row[0]) * (len(out[-1]) + 1) <= budget:
            out[-1].append(row)
        else:
            out.append([row])
    return out


def batch(rows, pad, device):
    width = max(len(ids) for ids, _ in rows)
    ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in rows], device=device)
    labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in rows], device=device)
    mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in rows], device=device)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def counted(rows):
    """Токенов ответа, по которым считается loss (первый токен строки не предсказывается)."""
    return sum(sum(y != -100 for y in labels[1:]) for _, labels in rows)


def loss_of(model, rows, pad, budget, device, backward=False):
    """Средний loss на токен ответа по всем rows; backward — сразу копит градиенты порциями."""
    total, answers = 0.0, counted(rows)
    for part in pieces(rows, budget):
        share = counted(part) / answers
        loss = model(**batch(part, pad, device), use_cache=False).loss
        if backward:
            (loss * share).backward()
        total += loss.item() * share
    return total


def rate(step, total, peak, warmup):
    """Разгон, потом плавно вниз до нуля (cosine)."""
    if TRAIN["schedule"] != "cosine":
        raise SystemExit(f"незнакомое расписание в config.toml: {TRAIN['schedule']}")
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def answers(model, tokenizer, n, rows=100, max_new_tokens=EXAM["max_tokens"]):
    """generate(prompt, n) для бенча. Все задачи пишутся большими пачками заранее: карта оплачивается
    по времени, а по одной задаче бенч занял бы дольше самого обучения."""
    asked = [prompt(t) for t in load_tasks()]
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    model.eval()
    ready = {q: [] for q in asked}
    queue = [q for q in asked for _ in range(n)]
    device = next(model.parameters()).device
    for start in range(0, len(queue), rows):
        part = queue[start : start + rows]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for q in part
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=EXAM["temperature"],
            top_p=EXAM["top_p"],
            top_k=EXAM["top_k"],
            use_cache=True,
            eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
            pad_token_id=tokenizer.pad_token_id,
        )
        said = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        for q, text in zip(part, said, strict=True):
            ready[q].append(text)
        note(f"ответы для бенча: {min(start + rows, len(queue))} из {len(queue)}")
    tokenizer.padding_side = side
    return lambda q, count: ready[q][:count]


def load(source, loops, device, kernel):
    want = CONFIG["model"]
    if want["precision"] != "bf16" or want["quantization"]:
        raise SystemExit("Dory учится только в BF16 и без сжатия, а в config.toml стоит другое")
    from nemo_automodel.components.models.common import BackendConfig  # noqa: PLC0415
    from nemo_automodel.components.models.dory2.model import Dory2ForCausalLM  # noqa: PLC0415

    # te и compile_norm выключены: Transformer Engine собирается долго, а карта оплачивается по времени
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch",
        rope_fusion=False,
        gated_delta_product=kernel,
        compile_norm=False,
    )
    model = Dory2ForCausalLM.from_pretrained(
        source, backend=backend, dtype=torch.bfloat16, checkpoint_group_size=2
    ).to(device)
    model.config.n_recurrent_loops = loops
    kinds = {str(p.dtype).removeprefix("torch.") for p in model.parameters()}
    if kinds != {"bfloat16"}:
        raise SystemExit(f"веса пришли не в исходном размере BF16: {kinds}")
    note(f"точность базы: bfloat16, без сжатия: да · проходов петли: {loops}")
    return model


def adapter(model, r):
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    config = LoraConfig(
        r=r, lora_alpha=r, lora_dropout=TRAIN["lora_dropout"], bias="none", target_modules=list(TARGETS)
    )
    model = get_peft_model(model, config)
    lora = [p for p in model.parameters() if p.requires_grad]
    note(
        f"обучаемых чисел: {sum(p.numel() for p in lora):,} из {sum(p.numel() for p in model.parameters()):,}"
    )
    return model, lora


def probe(model, lora, train, pad, a, device):
    """Самый тяжёлый шаг до всего остального: не хватит памяти или сломан градиент — узнаем за копейки."""
    model.train()
    heavy = sorted(train, key=lambda r: -len(r[0]))[:GROUP]
    loss = loss_of(model, heavy, pad, a.tokens, device, backward=True)
    alive = sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in lora)
    model.zero_grad(set_to_none=True)
    if not math.isfinite(loss) or not alive:
        raise SystemExit(f"проба не прошла: loss {loss}, живых градиентов {alive} из {len(lora)}")
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0
    if a.keep and device == "cuda" and peak > 0.95 * torch.cuda.get_device_properties(0).total_memory / 2**30:
        # Windows молча занимает обычную память вместо ошибки, и обучение идёт в десятки раз дольше
        raise SystemExit(f"карты не хватает: на пике {peak:.0f} ГБ. Нужно меньше токенов за раз (--tokens)")
    note(f"проба самого тяжёлого шага прошла: loss {loss:.3f}, памяти на пике {peak:.0f} ГБ")


def adam(lora, lr):
    """Оптимизатор из config.toml — тот же, что у остальных моделей."""
    if TRAIN["optimizer"] == "adamw_8bit":
        import bitsandbytes  # noqa: PLC0415

        return bitsandbytes.optim.AdamW8bit(lora, lr=lr, weight_decay=TRAIN["weight_decay"])
    if TRAIN["optimizer"] == "adamw_torch":
        return torch.optim.AdamW(lora, lr=lr, weight_decay=TRAIN["weight_decay"])
    raise SystemExit(f"незнакомый оптимизатор в config.toml: {TRAIN['optimizer']}")


def save_point(path, lora, optimizer, **rest):
    """Точка сохранения целиком или никак: обрыв во время записи не портит прошлую."""
    fresh = path.with_suffix(".new")
    torch.save({"lora": [p.detach().cpu() for p in lora], "optimizer": optimizer.state_dict(), **rest}, fresh)
    fresh.replace(path)


def load_point(path, lora, optimizer):
    point = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for p, was in zip(lora, point.pop("lora"), strict=True):
            p.copy_(was)
    optimizer.load_state_dict(point.pop("optimizer"))
    return point


def fit(model, lora, train, held, pad, a, device):
    order = list(range(len(train)))
    random.Random(SEED).shuffle(order)
    groups = [[train[i] for i in order[s : s + GROUP]] for s in range(0, len(order), GROUP)]
    total = math.ceil(len(groups) * a.epochs)
    warmup = max(1, math.ceil(total * TRAIN["warmup"]))
    optimizer = adam(lora, a.lr)
    note(f"шагов: {total}, по {GROUP} примеров в шаге; шаг обучения до {a.lr:g}")
    began, best, recent, stats = time.time(), None, [], {}
    step, spent, point = 0, 0.0, a.out / "point.pt"
    if a.keep and point.exists():
        was = load_point(point, lora, optimizer)
        if was["total"] != total:
            raise SystemExit(f"точка сохранения от другого обучения: там шагов {was['total']}, здесь {total}")
        step, best, stats, spent = was["step"], was["best"], was["stats"], was["minutes"]
        note(f"продолжаю с шага {step} из {total}")
    first = step
    while step < total:
        now = rate(step, total, a.lr, warmup)
        for g in optimizer.param_groups:
            g["lr"] = now
        model.train()
        recent.append(loss_of(model, groups[step % len(groups)], pad, a.tokens, device, backward=True))
        force = float(torch.nn.utils.clip_grad_norm_(lora, TRAIN["max_grad_norm"]))
        if not math.isfinite(force) or not math.isfinite(recent[-1]):
            raise SystemExit(f"обучение сорвалось на шаге {step + 1}: loss {recent[-1]}, сила шага {force}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        head = f"этап 5/6 · шаг {step}/{total} ({step / total:.0%})"
        if step % 10 == 0:
            loss = sum(recent) / len(recent)
            print(f"  {head} · loss {loss:.4g} · сила шага {force:.4g} · шаг обучения {now:.4g}", flush=True)
            stats["train_loss"], recent = loss, []
        if step % a.check == 0 or step == total:
            model.eval()
            with torch.no_grad():
                seen = loss_of(model, held, pad, a.tokens * 2, device)
            trend = "" if best is None else (" ↓ лучше" if seen < best else " ↑ хуже — следи: переобучение?")
            best = seen if best is None else min(best, seen)
            stats["eval_loss"] = seen
            print(f"  ✔ ПРОВЕРКА на eval · {head} · eval_loss {seen:.4f}{trend}", flush=True)
            if a.keep:
                minutes = spent + (time.time() - began) / 60
                save_point(
                    point, lora, optimizer, total=total, step=step, best=best, stats=stats, minutes=minutes
                )
                note(f"сохранено на шаге {step}: после обрыва продолжу отсюда")
        if a.keep and step == first + 20:
            left = (time.time() - began) / 20 * (total - step) / 60
            note(f"скорость понятна: обучению осталось примерно {left:.0f} мин")
    return stats | {"steps": total, "minutes": spent + (time.time() - began) / 60}


def rehearse(tokenizer, a):
    """Всё, что можно проверить без видеокарты и без денег: импорты, разметка и длина каждого примера."""
    from fla.modules.causal_conv1d import causal_conv1d  # noqa: F401, PLC0415
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401, PLC0415
    from nemo_automodel.components.models.dory2.model import Dory2ForCausalLM  # noqa: F401, PLC0415
    from peft import get_peft_model  # noqa: F401, PLC0415

    adam([torch.nn.Parameter(torch.zeros(1))], a.lr)
    for part in ("train", "eval"):
        rows = load_rows(tokenizer, a.data / f"{part}.jsonl", a.max_seq)
        sizes = sorted(len(ids) for ids, _ in rows)
        cut = sum(s >= a.max_seq for s in sizes)
        note(
            f"{part}: {len(rows)} примеров, {sum(sizes):,} токенов, середина {sizes[len(sizes) // 2]}, обрезано {cut}"
        )
    ids, labels = rows[0]
    note(
        f"ответ начинается с: {tokenizer.decode([i for i, y in zip(ids, labels, strict=True) if y != -100])[:80]!r}"
    )
    note(f"конец ответа: {tokenizer.convert_ids_to_tokens(ids[-1])}, добивка: {tokenizer.pad_token}")
    note("репетиция прошла")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--saltic-home", type=Path)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument(
        "--loops", type=int, default=CONFIG["dory"]["loops"], help="проходов петли в обучении и в бенче"
    )
    ap.add_argument("--lora-r", type=int, default=TRAIN["lora_r"])
    ap.add_argument("--lr", type=float, default=TRAIN["lr"])
    ap.add_argument("--max-seq", type=int, default=TRAIN["max_seq"])
    ap.add_argument(
        "--tokens", type=int, default=CONFIG["dory"]["tokens"], help="токенов на видеокарте за раз"
    )
    ap.add_argument("--epochs", type=float, default=TRAIN["epochs"], help="проходов по всем примерам")
    ap.add_argument(
        "--check", type=int, default=TRAIN["check_every"], help="проверка на eval раз в столько шагов"
    )
    ap.add_argument("--bench-n", type=int, default=EXAM["n"])
    ap.add_argument("--bench-rows", type=int, default=100, help="ответов бенча на карте за раз")
    ap.add_argument(
        "--keep", action="store_true", help="сохраняться при каждой проверке и продолжать с места"
    )
    ap.add_argument("--kernel", default="fla", choices=("fla", "torch"))
    ap.add_argument("--rehearse", action="store_true", help="проверить библиотеки и данные без видеокарты")
    a = ap.parse_args(argv)
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    judge = {"saltic_home": a.saltic_home, "n": a.bench_n, "k": a.bench_n}
    torch.manual_seed(SEED)
    if a.rehearse:
        rehearse(PreTrainedTokenizerFast.from_pretrained(a.model), a)
        return

    stage(1, f"загрузка {a.model}", "базовая модель в исходном размере, без сжатия")
    if device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        note(f"видеокарта: {gpu.name}, {gpu.total_memory / 2**30:.0f} ГБ")
    # не AutoTokenizer: он сперва читает настройки модели, а такой модели transformers не знает
    tokenizer = PreTrainedTokenizerFast.from_pretrained(a.model)
    pad = tokenizer.pad_token_id
    train = load_rows(tokenizer, a.data / "train.jsonl", a.max_seq)
    held = load_rows(tokenizer, a.data / "eval.jsonl", a.max_seq)
    model = load(a.model, a.loops, device, a.kernel)
    model, lora = adapter(model, a.lora_r)
    probe(model, lora, train, pad, a, device)

    stage(2, "бенч до обучения", "точка отсчёта: что модель умеет на Saltic сейчас")
    if a.keep and (a.out / "bench_before.json").exists():
        note("уже сдан до обрыва, второй раз не нужен")
    else:
        ready = answers(model, tokenizer, a.bench_n, a.bench_rows)
        bench(ready, a.compiler, report=a.out / "bench_before.json", **judge)

    stage(3, f"LoRA r={a.lora_r}", "адаптер уже надет и пока равен нулю: учим его, а не всю модель")
    stage(4, "данные", "пары «задача → код на Saltic», те же, что у Gemma и Granite")
    note(f"train: {len(train)} примеров, eval: {len(held)} (eval — файлы, которых нет в train)")

    stage(5, "обучение", "модель видит задачу и учится выдавать ответ; loss считается только по ответу")
    stats = fit(model, lora, train, held, pad, a, device)
    (a.out / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    note(f"итог обучения: {json.dumps(stats)}")

    stage(6, "сохранение и бенч после", "сначала адаптер на диск, потом сравнить с этапом 2")
    model.save_pretrained(a.out / "lora")
    tokenizer.save_pretrained(a.out / "lora")
    ready = answers(model, tokenizer, a.bench_n, a.bench_rows)
    bench(ready, a.compiler, report=a.out / "bench_after.json", **judge)
    note(f"готово за {(time.time() - T0) / 60:.0f} мин")


if __name__ == "__main__":
    main()
