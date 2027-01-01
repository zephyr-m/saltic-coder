"""Дообучение saltic_coder на Kaggle одной командой (ZEP-151): python -m saltic_coder.launch.

Ноутбук — saltic_coder/kaggle_train.py, в который вписаны аргументы обучения и сам пакет
saltic_coder (архивом в base64): репозиторий приватный, клонировать его Kaggle не может.
Метаданные — с GPU и интернетом. Ключ — KAGGLE_API_TOKEN или KAGGLE_USERNAME + KAGGLE_KEY
(секреты репозитория; workflow .github/workflows/saltic-coder.yml).

Есть HF_TOKEN — итог (GGUF и адаптер) уходит в Hugging Face, в репозиторий <пользователь>/HF_REPO.

--from-version N (ZEP-152) — доучивание: адаптер из вывода версии N уходит набором данных
Kaggle DATASET и подключается к ноутбуку; данные — учебные программы и выборка из репозиториев,
бенч «до» пропускается.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from saltic_coder import brief, card, charts, dashboard
from saltic_coder import kaggle as kaggle_run
from saltic_coder.settings import CONFIG

ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "saltic-coder"  # модель на Hugging Face: <пользователь токена>/saltic-coder
BASE_TAG = "gemma4-e2b"  # база в имени файла: адаптер подходит только к ней
MODEL_ARG = re.compile(r"--model[ =](\S+)")  # другая база — в аргументах обучения (дуэль, ZEP-429)
PUSHED = re.compile(r"[Kk]ernel version (\d+)")  # «Kernel version 5 successfully pushed»

SLUG = "saltic-coder"
EVERY = 60  # с между обновлениями хода прогона на GitHub; чаще незачем — Kaggle опрашивается раз в минуту
TAIL = 200  # строк лога Kaggle в обновлении; из них бот собирает кнопку «Лог»
DATASET = f"{kaggle_run.USER}/{SLUG}-lora"  # адаптер для доучивания (ZEP-152)
# доучивание: программы + часть примеров из репозиториев, чтобы не забыть остальное
CONTINUE_COLLECT = f"--sample {CONFIG['continue']['sample']}"
CONTINUE_TRAIN = "--skip-bench-before"  # шаг train.py берёт из config.toml


RAW = re.compile(r'^\{"stream_name":.*?"data":"')  # длинную строку Kaggle отдаёт обрезанным JSON
CARET = re.compile(r"\^([@-_])")  # байты 0x80–0x9F Kaggle печатает «шапкой»: 0x88 → «^H»


def unmangle(text):
    """Поток `kaggle kernels logs --follow` читает UTF-8 как latin-1 («шаг» → «Ñ^HÐ°Ð³»), а управляющие
    байты 0x80–0x9F печатает как ^X. Возвращаем байты как были и читаем UTF-8 построчно;
    строка не разобралась — оставляем как есть. Длинная приходит обрезанным JSON: берём из него текст,
    половину буквы на обрыве выбрасываем."""
    fixed = []
    for line in text.split("\n"):
        cut = RAW.match(line)
        line = line[cut.end() :] if cut else line  # noqa: PLW2901
        raw = (
            CARET.sub(lambda m: chr(0x40 + ord(m.group(1))), line)
            if "Ð" in line or "Ñ" in line or "â" in line
            else line
        )
        try:
            fixed.append(raw.encode("latin-1").decode("utf-8", errors="ignore" if cut else "strict"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            fixed.append(line)
    return "\n".join(fixed)


MEASURE = re.compile(r"замер · (.+?): (решает .+)")  # строки train.probe
RETRY = (0, 5, 20, 60)  # с перед попытками отправить в Телеграм: сеть раннера моргает
REPORTED = []  # итог прогона уже ушёл в Телеграм


class Progress:
    """Ход прогона в задаче GitHub (ZEP-151): журнал шага Actions виден только после конца шага,
    а задачу читают когда угодно. Одна задача на прогон, один комментарий, правится раз в EVERY с.
    Нет GITHUB_TOKEN (запуск с машины) — молчит. Сбой GitHub прогон не роняет."""

    def __init__(self, title, env=os.environ, name=None):
        self.title, self.env, self.name = title, env, name or title
        self.token, self.repo = env.get("GITHUB_TOKEN"), env.get("GITHUB_REPOSITORY")
        self.issue = self.comment = None
        self.last = 0.0
        self.measured = set()  # какие замеры переноса уже ушли
        self.log, self.sent = "", 0  # последний лог и сколько порций уже показано в Телеграме
        self.graded = False  # баллы бенча после обучения уже ушли
        self.stage = self.checked = 0  # о каком этапе и скольких проверках обычного обучения уже сказано
        if self.token and self.repo:
            run = (
                f"{env.get('GITHUB_SERVER_URL', '')}/{self.repo}/actions/runs/{env.get('GITHUB_RUN_ID', '')}"
            )
            made = self._api("POST", "issues", {"title": title, "body": f"Прогон: {run}", "labels": [SLUG]})
            self.issue = made and made["number"]

    def _api(self, method, path, body):
        req = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}/{path}",
            data=json.dumps(body).encode(),
            method=method,
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except (urllib.error.URLError, OSError, ValueError) as e:
            print(f"::warning::ход прогона на GitHub не записан: {e}", flush=True)
            return None

    def follow(self, kid, path):
        """Живой лог: разовый `kaggle kernels logs` отдаёт лог только после конца прогона,
        поток идёт через --follow — пишем его в файл и берём хвост оттуда. Поток закрылся
        (ноутбук ещё в очереди, обрыв) — на следующем опросе открываем заново: сервер
        отдаёт лог с начала, поэтому файл пишется заново, а не дописывается."""
        self.kid, self.live = kid, path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as sink:
            self.proc = subprocess.Popen(
                ["kaggle", "kernels", "logs", kid, "--follow"], stdout=sink, stderr=sink
            )
        return self.proc

    def stop(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()

    def __call__(self, status, log, force=False):
        if (
            getattr(self, "proc", None)
            and self.proc.poll() is not None
            and not any(d in status for d in kaggle_run.DONE)
        ):
            self.follow(self.kid, self.live)
        live = getattr(self, "live", None)
        if live and live.exists() and live.stat().st_size and not log.strip():
            log = unmangle(live.read_text(encoding="utf-8", errors="replace"))
        log = brief.plain(log)
        self.log = log.replace("\\n", "\n")
        if not force:  # последняя порция уйдёт с итогом
            self.tell()
        if not self.issue or (not force and time.time() - self.last < EVERY):
            return
        self.last = time.time()
        tail = "\n".join(log.strip().splitlines()[-TAIL:])[-60000:]
        body = {
            "body": f"**{status.strip() or '…'}** · {time.strftime('%H:%M UTC', time.gmtime())}\n\n"
            f"```\n{brief.render(self.title, status, log)}\n```\n\n```\n{tail}\n```"
        }
        if self.comment:
            self._api("PATCH", f"issues/comments/{self.comment}", body)
        else:
            made = self._api("POST", f"issues/{self.issue}/comments", body)
            self.comment = made and made["id"]

    def tell(self):
        """Закончилась порция — новая картинка в Телеграм, со звуком. Старые не правим и не удаляем:
        по ним видно, как росли кривые (ZEP-201)."""
        for name, result in MEASURE.findall(self.log):
            if name not in self.measured:
                self.measured.add(name)
                self.event(f"🔬 {self.name}\nзамер {name}: {result}")
        self.steps()
        if not self.graded and (score := brief.exam(self.log)):
            self.graded = True
            self.event(f"🎓 {self.name}\n{score}")
        done = max(dashboard.portions(self.log), default=0)
        if done > self.sent:
            stage, share, _ = brief.position(self.log)
            share = share if stage == 5 else 1  # после последней порции идёт уже бенч
            text = f"🐣 {self.name}\nпорция {done} закончена, пройдено {share:.0%} обучения"
            if self.picture(text, silent=False):
                self.sent = done

    def steps(self):
        """Обычное обучение: новый этап и каждая проверка на незнакомых файлах. У самообучения — порции."""
        if "самообучение с компилятором" in self.log:
            return
        stage, _, _ = brief.position(self.log)
        checked, text = brief.checkup(self.log)
        if checked > self.checked:
            self.checked = checked
            if stage == 5:  # сводка сама говорит, какой этап
                self.stage = stage
                self.event(f"🐣 {self.name}\n{text}")
        if stage > self.stage:
            self.stage = stage
            self.event(f"▶️ {self.name}\nЭтап {stage} из {len(brief.STEPS)}: {brief.STEPS[stage - 1]}")

    def picture(self, text, silent):
        """Дашборд с подписью новым сообщением; True — дошло. Рисовать нечего или сбой — False."""
        try:
            photo = dashboard.draw(self.name, self.log, Path(tempfile.gettempdir()) / "dashboard.png")
        except Exception as e:  # прогон важнее картинки
            kaggle_run._note("warning", f"дашборд не нарисован: {type(e).__name__} {e}")
            return False
        body = {"caption": text[:1000], "disable_notification": silent}
        return bool(photo and bot("sendPhoto", body, self.env, photo))

    def event(self, text):
        """Событие прогона — сообщением со звуком."""
        telegram(text, self.env, silent=False)

    def close(self, ok, text=""):
        REPORTED.append(ok)
        run = f"{self.env.get('GITHUB_SERVER_URL', '')}/{self.repo}/actions/runs/{self.env.get('GITHUB_RUN_ID', '')}"
        text = f"{'✅' if ok else '❌'} {self.name}\n{text}\n{run if self.repo else ''}".strip()
        if not (ok and self.picture(text, silent=False)):  # итог — картинкой с экзаменом, со звуком
            telegram(text, self.env)
        if self.issue:
            reason = "completed" if ok else "not_planned"
            self._api("PATCH", f"issues/{self.issue}", {"state": "closed", "state_reason": reason})


def multipart(body, photo):
    """Поля и файл photo одним запросом multipart/form-data: (тело, Content-Type)."""
    edge = uuid.uuid4().hex
    parts = [
        f'--{edge}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n'
        f"{v if isinstance(v, str) else json.dumps(v)}\r\n"
        for k, v in body.items()
    ]
    head = f'--{edge}\r\nContent-Disposition: form-data; name="photo"; filename="photo.png"\r\n'
    head += "Content-Type: image/png\r\n\r\n"
    data = "".join([*parts, head]).encode() + Path(photo).read_bytes() + f"\r\n--{edge}--\r\n".encode()
    return data, f"multipart/form-data; boundary={edge}"


def bot(method, body, env=os.environ, photo=None):
    """Метод Bot API своего бота (ZEP-193). Нет TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID — молчит;
    сбой Телеграма прогон не роняет."""
    token, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return None
    if photo:
        data, kind = multipart({"chat_id": chat, **body}, photo)
    else:
        data = json.dumps({"chat_id": chat, "disable_web_page_preview": True, **body}).encode()
        kind = "application/json"
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/{method}", data=data, headers={"Content-Type": kind}
    )
    tries = (
        RETRY if method in ("sendMessage", "sendPhoto") else RETRY[:1]
    )  # правка повторится сама через минуту
    for pause in tries:
        time.sleep(pause)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.load(resp)
        except (urllib.error.URLError, OSError, ValueError) as e:
            code = getattr(e, "code", None)
            print(f"Телеграм: {method} не прошёл ({type(e).__name__} {code or ''})", flush=True)  # без токена
            if code and code != 429 and code < 500:
                return None  # неверный токен или чат: повтор не поможет
    return None


def telegram(text, env=os.environ, silent=False):
    """Отдельное сообщение; по умолчанию со звуком."""
    sent = bot("sendMessage", {"text": text[:4000], "disable_notification": silent}, env) is not None
    if sent:
        print("Телеграм: отправлено", flush=True)
    return sent


def package():
    """Пакет saltic_coder архивом tar.gz в base64 — без __pycache__."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(
            ROOT / "saltic_coder",
            arcname="saltic_coder",
            filter=lambda i: None if "__pycache__" in i.name else i,
        )
    return base64.b64encode(buf.getvalue()).decode()


def kernel(work, train_args="", collect_args="", lora=None, lora_sha=""):
    """Папка ноутбука: kaggle_train.py с вписанными пакетом и аргументами, метаданные с GPU.
    lora — набор данных Kaggle с адаптером для доучивания, lora_sha — sha256 его весов: ноутбук сверит."""
    work.mkdir(parents=True, exist_ok=True)
    code = (ROOT / "saltic_coder" / "kaggle_train.py").read_text(encoding="utf-8")
    code = code.replace('os.environ.get("SALTIC_CODER_PACKAGE", "")', repr(package()))
    code = code.replace('os.environ.get("SALTIC_CODER_ARGS", "")', repr(train_args))
    code = code.replace('os.environ.get("SALTIC_CODER_COLLECT", "")', repr(collect_args))
    code = code.replace('os.environ.get("SALTIC_CODER_LORA", "")', repr(lora or ""))
    code = code.replace('os.environ.get("SALTIC_CODER_LORA_SHA", "")', repr(lora_sha))
    (work / "kaggle_train.py").write_text(code, encoding="utf-8")
    meta = {
        "id": f"{kaggle_run.USER}/{SLUG}",
        "title": SLUG,
        "code_file": "kaggle_train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "competition_sources": [],
        "kernel_sources": [],
        "dataset_sources": [lora] if lora else [],
    }
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta["id"]


def upload_lora(version, work):
    """Адаптер из вывода версии N → свой набор данных этой версии, DATASET-vN; возвращает (набор, sha256
    весов). Один общий набор нельзя: после новой загрузки Kaggle отвечает ready про прошлую версию, и
    ноутбук берёт чужой адаптер — так v0.4 выучилась от v0.3 вместо ранга 64 (ZEP-162). Качаем
    только lora/: в выводе бывают гигабайты GGUF, раннеру GitHub они ни к чему."""
    dataset = f"{DATASET}-v{version}"
    got = work / "output"
    kid = f"{kaggle_run.USER}/{SLUG}/{version}"
    kaggle_run._kaggle("kernels", "output", kid, "-p", str(got), "--file-pattern", "lora/")
    # счёт стажировки прошлого прогона: какие задачи уже решает, каких не видела (ZEP-307)
    subprocess.run(
        ["kaggle", "kernels", "output", kid, "-p", str(got), "--file-pattern", "practice.json"], check=False
    )
    for state in sorted(got.rglob("practice.json"))[:1]:
        shutil.copy(state, ROOT / "saltic_coder" / "practice" / "state.json")
        print("счёт стажировки прошлой версии взят: продолжаем с того же места", flush=True)
    configs = sorted(got.rglob("adapter_config.json"))
    if not configs:
        kaggle_run._note("error", f"в выводе {kid} нет адаптера (lora/adapter_config.json)")
        sys.exit(1)
    data = work / "dataset"
    sha = hashlib.sha256((configs[0].parent / "adapter_model.safetensors").read_bytes()).hexdigest()
    shutil.copytree(configs[0].parent, data)
    meta = {"title": f"{SLUG} lora v{version}", "id": dataset, "licenses": [{"name": "CC0-1.0"}]}
    (data / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in data.iterdir()) / 2**20
    print(f"адаптер версии {version}: {size:.0f} МБ → набор данных {dataset}", flush=True)
    made = subprocess.run(
        ["kaggle", "datasets", "create", "-p", str(data), "-q"], capture_output=True, text=True, check=False
    )
    if (
        made.returncode
    ):  # набор этой версии уже есть: вывод версии не меняется, берём его (sha сверит ноутбук)
        print(made.stdout.strip(), made.stderr.strip(), flush=True)
    # пока Kaggle разбирает загрузку, ноутбук набор не видит
    end = time.time() + 1800
    while time.time() < end:
        status = subprocess.run(
            ["kaggle", "datasets", "status", dataset], capture_output=True, text=True, check=False
        )
        print(f"набор данных: {status.stdout.strip()}", flush=True)
        if "ready" in status.stdout:
            return dataset, sha
        time.sleep(30)
    kaggle_run._note("error", f"набор данных {dataset} не готов за 30 мин")
    sys.exit(1)


def base_tag(train_args=""):
    """База для имён: ibm-granite/granite-4.2-3b → granite-4.2-3b; не названа — Gemma."""
    named = MODEL_ARG.search(train_args)
    if not named or "gemma-4-e2b" in named[1].lower():
        return BASE_TAG
    return named[1].rsplit("/", 1)[-1].lower()


def hub_repo(train_args=""):
    """Репозиторий на Hugging Face: у каждой соперницы свой, уборка и карточка Gemma её не касаются."""
    tag = base_tag(train_args)
    return HF_REPO if tag == BASE_TAG else f"{HF_REPO}-{tag}"


def model_name(version, train_args=""):
    """Имя модели в Hugging Face: проект, база, версия модели (поколение: 0.2, 0.3…), не номер
    ноутбука Kaggle — там считаются и отменённые прогоны."""
    return f"{SLUG}-{base_tag(train_args)}-{card.label(version)}"


def hub_path(f, name):
    """gemma-4-E2B-it.Q4_K_M.gguf → saltic-coder-gemma4-e2b-v0.2.Q4_K_M.gguf; адаптер — в <имя>-lora/."""
    if f.suffix == ".gguf":
        return f"{name}.{f.name.split('.')[-2]}.gguf"
    if f.suffix == ".png":
        return f"charts/{f.name}"
    return f"{name}-lora/{f.name}"


def release_tag(model_version):
    """Тег версии на Hugging Face: у любой названной версии, и у промежуточной (v0.4-r64-sft, ZEP-192)."""
    return card.label(model_version) if model_version else None


def to_hub(out, label, name, env=os.environ, tag=None, card_row=None, want=(), hf_repo=HF_REPO):
    """GGUF и адаптер из вывода → Hugging Face под именем name, одним коммитом с подписью прогона;
    card_row — строка версии в таблицу «Версии» README; tag — тег версии на этот коммит
    (уже был — переезжает, чтобы повторный экспорт попал в тег). want — файлы, без которых
    прогон неудачен: возвращаются те, которых в main нет. Нет токена — молчит."""
    token = env.get("HF_TOKEN")
    files = sorted(out.rglob("*.gguf")) + sorted(p for p in out.rglob("lora/*") if p.is_file())
    files += sorted(out.glob("charts/*.png"))
    if not token or not files:
        return None
    from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415 — нужен только при выгрузке

    api = HfApi(token=token)
    repo = f"{api.whoami()['name']}/{hf_repo}"
    api.create_repo(repo, private=False, exist_ok=True)  # открытые: пульт читает баллы без ключа (ZEP-429)
    ops = [CommitOperationAdd(path_in_repo=hub_path(f, name), path_or_fileobj=f) for f in files]
    bench = next(iter(sorted(out.rglob("bench_after.json"))), None) if tag and card_row else None
    if bench:
        score = out / f"bench-{tag}.json"
        score.write_text(
            json.dumps(card.slim(json.loads(bench.read_text(encoding="utf-8")))), encoding="utf-8"
        )
        bench = score
        ops.append(CommitOperationAdd(path_in_repo=f"bench/{tag}.json", path_or_fileobj=bench))
    if card_row:
        try:
            old = Path(api.hf_hub_download(repo, "README.md")).read_text(encoding="utf-8")
        except Exception as e:  # карточки ещё нет или сеть: файлы важнее строки
            print(f"Hugging Face: карточку не прочитать ({e}) — строку версии не пишу", flush=True)
        else:
            new = card.upsert(old, card_row)
            if bench:  # имя файла, команды, цифры и сравнение с прошлой версией (ZEP-199)
                from saltic_coder import hub  # noqa: PLC0415

                try:
                    here = {f"bench/{tag}.json": bench}
                    seen = {*api.list_repo_files(repo), *here}
                    new = card.refresh(
                        new,
                        hub.benches(api, repo, seen, here),
                        model=name.removesuffix(tag),
                        links=f"https://huggingface.co/{repo}",
                    )
                except Exception as e:  # модель важнее карточки
                    kaggle_run._note("warning", f"карточка обновлена только таблицей версий: {e}")
            if new != old:
                ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=new.encode("utf-8")))
                print(f"Hugging Face: в карточку, таблица «Версии»: {card_row}", flush=True)
    api.create_commit(repo, operations=ops, commit_message=label)
    print(f"Hugging Face: {len(ops)} файлов → https://huggingface.co/{repo}", flush=True)
    if tag:
        if tag in [t.name for t in api.list_repo_refs(repo).tags]:
            api.delete_tag(repo, tag=tag)  # тег переезжает на свежий коммит
        api.create_tag(repo, tag=tag)
        print(f"Hugging Face: тег {tag} → https://huggingface.co/{repo}/tree/{tag}", flush=True)
    lost = card.missing(api.list_repo_files(repo), want)
    print(
        f"Hugging Face: проверка main — {'нет ' + ', '.join(lost) if lost else 'все нужные файлы на месте'}",
        flush=True,
    )
    if tag and not lost:
        from saltic_coder import hub  # noqa: PLC0415 — нужен только при выгрузке

        try:
            hub.tidy(api, repo, card.unlabel(tag), model=name.removesuffix(tag))
        except Exception as e:  # модель уже выложена: уборка прогон не роняет, но видна
            kaggle_run._note("warning", f"уборка main на Hugging Face не прошла: {e}")
    return repo, lost


def past_exams(env=os.environ):
    """Баллы прошлых версий с Hugging Face — в docs/bench: с ними сравнивает дашборд. Сбой не мешает."""
    if not env.get("HF_TOKEN"):
        return
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415 — нужен только с ключом

    try:
        repo = f"{HfApi(token=env['HF_TOKEN']).whoami()['name']}/{HF_REPO}"
        got = snapshot_download(repo, allow_patterns="bench/*v*.json", token=env["HF_TOKEN"])
        shutil.copytree(Path(got) / "bench", dashboard.BENCH, dirs_exist_ok=True)
    except Exception as e:  # сравнение останется с версиями из репозитория
        kaggle_run._note("warning", f"баллы прошлых версий не скачаны: {type(e).__name__}")


def watch_on(version, a, env=os.environ):
    """Новый job того же workflow, который следит за версией version до конца; True — запущен."""
    inputs = {"attach": version, "train_args": a.train_args}
    inputs |= {"from_version": a.from_version or "", "model_version": a.model_version or ""}
    inputs["ticket"] = env.get("TICKET") or ""  # тот же запуск: пульт узнаёт его по номеру
    req = urllib.request.Request(
        f"https://api.github.com/repos/{env['GITHUB_REPOSITORY']}/actions/workflows/saltic-coder.yml/dispatches",
        data=json.dumps({"ref": env.get("GITHUB_REF_NAME") or "main", "inputs": inputs}).encode(),
        headers={"Authorization": f"Bearer {env['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"},
    )
    try:
        urllib.request.urlopen(req, timeout=30).close()
    except (urllib.error.URLError, OSError) as e:
        kaggle_run._note("error", f"слежку за версией {version} не передать: {e}")
        return False
    return True


def summary(out):
    """Сводки бенча до и после из вывода ноутбука: {"before": {...}, "after": {...}}."""
    found = {}
    for name in ("before", "after"):
        hits = sorted(out.rglob(f"bench_{name}.json"))
        if hits:
            found[name] = json.loads(hits[0].read_text(encoding="utf-8"))["summary"]
    return found


def transfer(out):
    """Перенос: сколько из 60 задач замера решала до обучения и после каждого шага — строкой для итога."""
    found = next(iter(sorted(out.rglob("probe.json"))), None)
    if not found:
        return ""
    steps = json.loads(found.read_text(encoding="utf-8"))
    ways = " → ".join(str(sum(ok > 0 for ok, *_ in rows.values())) for rows in steps.values())
    return f"\nнезнакомые задачи, которых не решала: {ways} из {len(next(iter(steps.values()), {}))}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-args", default="", help="доп. аргументы saltic_coder.train, например --epochs 2")
    ap.add_argument(
        "--collect-args", default="", help="доп. аргументы saltic_coder.collect, например --programs-repeat 3"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "out" / SLUG)
    ap.add_argument("--hours", type=float, default=5.5, help="сколько ждать (лимит job GitHub — 6 ч)")
    ap.add_argument(
        "--attach",
        metavar="ВЕРСИЯ",
        help="не пушить новую версию, а следить за идущей версией N (лог, итог, бенч)",
    )
    ap.add_argument("--model-version", help="версия модели в имени файла на Hugging Face, например 0.3")
    ap.add_argument(
        "--from-version",
        metavar="ВЕРСИЯ",
        help="доучить адаптер из вывода версии N на учебных программах (ZEP-152)",
    )
    a = ap.parse_args(argv)
    when = time.strftime("%d.%m %H:%M UTC", time.gmtime())
    version = a.attach
    past_exams()
    rival = "" if base_tag(a.train_args) == BASE_TAG else f" · {base_tag(a.train_args)}"
    name = f"Saltic Coder{rival} {card.label(a.model_version)}" if a.model_version else f"Saltic Coder{rival}"
    if a.attach:
        kid = (
            f"{kaggle_run.USER}/{SLUG}/{a.attach}"  # без версии Kaggle берёт последнюю — она может быть не та
        )
        progress = Progress(f"saltic-coder: слежу за версией {a.attach} на Kaggle, {when}", name=name)
    else:
        work = a.out / "kernel"
        shutil.rmtree(work, ignore_errors=True)
        lora, sha, collect_args, train_args = None, "", a.collect_args, a.train_args
        telegram(
            f"🚀 GitHub: прогон запущен{f', модель {card.label(a.model_version)}' if a.model_version else ''}",
            silent=False,
        )
        if a.from_version:
            lora, sha = upload_lora(a.from_version, a.out / "lora-upload")
            telegram(f"📦 GitHub → Kaggle: адаптер версии {a.from_version} загружен")
            collect_args = f"{CONTINUE_COLLECT} {a.collect_args}".strip()
            train_args = f"{CONTINUE_TRAIN} {a.train_args}".strip()
        kid = kernel(work, train_args, collect_args, lora, sha)
        what = f"доучивание версии {a.from_version}" if a.from_version else "обучение"
        if "--export-only" in a.train_args:
            what = f"сборка GGUF из версии {a.from_version}"
        progress = Progress(f"saltic-coder: {what} на Kaggle, {when}", name=name)
        pushed = kaggle_run._kaggle(
            "kernels", "push", "-p", str(work), "--accelerator", kaggle_run.ACCELERATOR
        )
        version = (PUSHED.findall(pushed) or ["?"])[-1]
        if version != "?":  # без версии Kaggle смотрит на последнюю — её может запушить соседний прогон
            kid = f"{kid}/{version}"
        progress.event(f"☁️ GitHub → Kaggle: ноутбук запущен, версия {version}")
    progress.follow(kid, a.out / "kaggle-live.log")
    status = kaggle_run._wait(kid, time.time() + a.hours * 3600, on_poll=progress)
    progress.stop()
    late = not any(d in status for d in kaggle_run.DONE) and version != "?" and os.environ.get("GITHUB_TOKEN")
    if late and watch_on(version, a):  # прогон длиннее job GitHub (6 ч): слежку берёт следующий job
        progress.event("⏭ у GitHub вышло время, слежу дальше новым прогоном; Kaggle учится как учился")
        REPORTED.append(True)
        return
    progress.event(f"⬇️ Kaggle → GitHub: ноутбук закончил ({status.strip() or 'время вышло'}), забираю файлы")
    kaggle_run._kaggle("kernels", "output", kid, "-p", str(a.out))
    # лог ноутбука — в артефакт целиком, хвост — в аннотацию: ошибку видно без захода на Kaggle
    log = subprocess.run(["kaggle", "kernels", "logs", kid], capture_output=True, text=True, check=False)
    (a.out / "kaggle.log").write_text(log.stdout, encoding="utf-8")
    progress(status, log.stdout, force=True)
    seen = summary(a.out)
    for name, s in seen.items():
        kaggle_run._note("notice", f"бенч {name}: {json.dumps(s, ensure_ascii=False)}")
    # только сборка GGUF (--export-only): бенча нет, итог — сам файл
    built = "--export-only" in a.train_args and any(a.out.rglob("*.gguf"))
    if "complete" not in status or ("after" not in seen and not built):
        tail = "\n".join(log.stdout.strip().splitlines()[-40:])
        why = status.strip() or "время вышло"
        kaggle_run._note(
            "error", f"Kaggle: {kid} не дошёл до бенча после обучения ({why}); хвост лога:\n{tail}"
        )
        progress.close(ok=False, text=f"Kaggle {kid}: не дошёл до бенча ({why})")
        sys.exit(1)
    label = f"{kid} (версия Kaggle {version}): {json.dumps(seen.get('after', {}), ensure_ascii=False)}"
    # без --model-version — номер ноутбука Kaggle с пометкой, чтобы не спутать с версией модели
    name = model_name(a.model_version or f"kaggle{version}", a.train_args)
    chart = charts.draw(charts.parse(unmangle(log.stdout)), a.out / "charts" / f"{name}.png", name)
    after = seen.get("after")
    row = None
    if after and a.model_version:  # у экспорта бенча нет — строку не трогаем
        how = f"доучивание версии Kaggle {a.from_version}" if a.from_version else "обучение с нуля"
        row = card.row(a.model_version, f"авто: {how}; `{a.train_args.strip() or 'по умолчанию'}`", after)
    hub = to_hub(
        a.out,
        label,
        name,
        tag=release_tag(a.model_version),
        card_row=row,
        want=card.expected(name, a.train_args),
        hf_repo=hub_repo(a.train_args),
    )
    repo, lost = hub or (None, [])
    if lost:
        kaggle_run._note("error", f"Hugging Face: после выгрузки нет {', '.join(lost)}")
        progress.close(ok=False, text=f"{name}: на Hugging Face нет {', '.join(lost)}")
        sys.exit(1)
    if repo:
        progress.event(f"🤗 GitHub → Hugging Face: {name} выложена, файлы проверены")
        kaggle_run._note("notice", f"модель на Hugging Face: https://huggingface.co/{repo}")
        if chart:  # в сводку прогона GitHub: картинка с Hugging Face
            print(
                f"\n![графики {name}](https://huggingface.co/{repo}/resolve/main/charts/{chart.name})",
                flush=True,
            )
    keys = ("solved", "tasks", "compile_rate")
    was = "".join(f", у {v} было {n}" for v, n in dashboard.past(progress.name, n=1))
    if after and all(k in after for k in keys):
        bench = f"решено {after['solved']} из {after['tasks']}{was}, код собрался в {after['compile_rate']:.0%} попыток"
    else:
        bench = f"бенч: {json.dumps(after, ensure_ascii=False)}" if after else "сборка GGUF"
    where = (
        f"https://huggingface.co/{repo}/tree/{release_tag(a.model_version) or 'main'}"
        if repo
        else "в Hugging Face не выгружено"
    )
    progress.close(ok=True, text=f"{bench}{transfer(a.out)}\n{where}")


def guarded(argv=None):
    """main, но падение до итога тоже видно в Телеграме."""
    try:
        main(argv)
    except BaseException as e:
        if not REPORTED and not isinstance(e, KeyboardInterrupt):  # слежку остановили руками — не поломка
            telegram(f"❌ saltic-coder: прогон упал до итога ({type(e).__name__})")
        raise


if __name__ == "__main__":
    guarded()
