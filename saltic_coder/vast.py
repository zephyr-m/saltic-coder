"""Обучение Dory на арендованной карте Vast.ai (ZEP-429). Кнопка: Actions → vast → Run workflow.

Путь: данные собираются здесь, на бесплатной машине GitHub → аренда карты → код и данные туда по SSH →
saltic_coder.dory учит и сдаёт бенч → адаптер и баллы обратно → карта уничтожается → Hugging Face.

Деньги берегут четыре замка, каждый сам по себе:
  1. потолок цены часа и потолок суммы — из них считается, сколько минут карте вообще жить;
  2. карта уничтожает себя сама, когда время вышло, даже если GitHub пропал;
  3. этот скрипт уничтожает её при любом конце, и удачном, и нет;
  4. последний шаг workflow (--cleanup) добивает всё, что осталось с нашей меткой.
Ключи Hugging Face и Телеграма на чужую машину не попадают: выкладывает GitHub.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from saltic_coder import card, launch
from saltic_coder.settings import CONFIG

API = "https://console.vast.ai/api/v0"
LABEL = "saltic-coder"  # по метке узнаём свои карты: чужие не трогаем
IMAGE = "pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime"  # torch той же версии, на которой NeMo собран
NAME, REPO = "saltic-coder-dory-2.0-4b", "saltic-coder-dory-2.0-4b"
CARDS = ("H100 SXM", "H100 PCIE", "H100 NVL", "A100 SXM4", "A100 PCIE")  # по порядку желания
SPARE = 6  # минут до смерти карты, когда уже пора забирать, что есть
BOOT = 15  # минут карте на то, чтобы подняться
KEEP = ("lora/", "bench_before.json", "bench_after.json", "train_stats.json")


class RefusedError(RuntimeError):
    """Vast ответил отказом: код и текст, без ключа."""


def api(method, path, body=None, tries=4):
    req = urllib.request.Request(
        f"{API}/{path}",
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Authorization": f"Bearer {os.environ['VAST_API_KEY']}", "Content-Type": "application/json"},
    )
    for turn in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            why = f"Vast {method} {path.split('?')[0]}: {e.code} {e.read()[:300].decode(errors='replace')}"
            if e.code not in (429, 500, 502, 503, 504) or turn == tries - 1:
                raise RefusedError(why) from None
        except OSError as e:
            if method == "PUT" or turn == tries - 1:  # аренда могла пройти: второй раз не просим
                raise RefusedError(f"Vast {method} {path}: {e}") from None
        time.sleep(4 * (turn + 1))
    raise RefusedError(f"Vast {method} {path}: не ответил")


def mine():
    got = api("GET", "instances/").get("instances") or []
    return [i for i in got if i.get("label") == LABEL]


def destroy(ident):
    """Уничтожить карту и убедиться, что её нет: живая карта ест деньги."""
    for turn in range(6):
        try:
            api("DELETE", f"instances/{ident}/", {})
        except RefusedError as e:
            print(f"  · {e}", flush=True)
        try:
            if all(i["id"] != ident for i in mine()):
                print(f"  · карта {ident} уничтожена, счётчик стоит", flush=True)
                return True
        except RefusedError as e:
            print(f"  · {e}", flush=True)
        time.sleep(5 * (turn + 1))
    launch.telegram(
        f"🚨 Карта Vast {ident} не уничтожается! Зайди на cloud.vast.ai → Instances и нажми Destroy"
    )
    return False


def money(usd):
    return f"${usd:.2f}".replace(".", ",")


class Purse(launch.Progress):
    """Ход прогона, где каждая сводка в Телеграм кончается деньгами: остаток, трата, потолок."""

    limit, hour, born, spent = 0.0, 0.0, None, None  # spent — итог, когда карты уже нет

    def purse(self):
        spent = self.spent
        if spent is None:
            spent = (time.time() - self.born) / 3600 * self.hour if self.born else 0.0
        try:
            credit = api("GET", "users/current/", tries=1).get("credit")
        except RefusedError:  # сводка важнее остатка
            credit = None
        left = f"на счету {money(credit)}, " if credit is not None else ""
        return f"Vast: {left}прогон уже съел {money(spent)}, потолок {money(self.limit)}"

    def event(self, text):
        super().event(f"{text}\n{self.purse()}")

    def close(self, ok, text=""):
        super().close(ok, f"{text}\n{self.purse()}")


def rank(offer):
    """Место карты в списке желания; не из списка — None."""
    name = offer.get("gpu_name", "").replace("_", " ").upper()
    return next((i for i, gpu in enumerate(CARDS) if name.startswith(gpu)), None)


def choose(offers, max_hour):
    """Подходящие карты: сперва быстрые, среди равных — подешевле. Трафик у части машин платный: такие мимо."""
    good = [
        o
        for o in offers
        if rank(o) is not None and o["dph_total"] <= max_hour and (o.get("inet_down_cost") or 0) <= 0.006
    ]
    return sorted(good, key=lambda o: (rank(o), o["dph_total"]))


def offers(max_hour):
    want = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "num_gpus": {"eq": 1},
        "gpu_ram": {"gte": 79000},
        "reliability": {"gte": 0.98},
        "inet_down": {"gte": 400},
        "cuda_max_good": {"gte": 13.0},
        "disk_space": {"gte": 70},
        "dph_total": {"lte": max_hour},
        "type": "ondemand",
        "allocated_storage": 60,
        "order": [["dph_total", "asc"]],
        "limit": 200,
    }
    found = choose(api("POST", "bundles/", want).get("offers") or [], max_hour)
    for o in found[:8]:
        print(f"  · {o['gpu_name']:<12} ${o['dph_total']:.2f}/ч · {o.get('geolocation')}", flush=True)
    return found


def onstart(key, seconds):
    """Первое, что делает карта: пускает нас по ключу и заводит часы на самоуничтожение."""
    bomb = (
        "import os,time,urllib.request as u;"
        f"time.sleep({int(seconds)});"
        "r=lambda:u.urlopen(u.Request('" + API + "/instances/'+os.environ['CONTAINER_ID']+'/',data=b'{}',"
        "method='DELETE',headers={'Authorization':'Bearer '+os.environ['CONTAINER_API_KEY'],"
        "'Content-Type':'application/json'}))\n"
        "while 1:\n"
        " try: r()\n"
        " except Exception as e: print(e)\n"
        " time.sleep(20)"
    )
    return (
        "export PATH=/opt/conda/bin:$PATH\n"
        f"cat > /root/bomb.py <<'END'\n{bomb}\nEND\n"
        "nohup python3 /root/bomb.py > /root/bomb.log 2>&1 &\n"
        "mkdir -p /root/.ssh && chmod 700 /root/.ssh\n"
        f"for i in $(seq 60); do grep -qF '{key}' /root/.ssh/authorized_keys 2>/dev/null || "
        f"echo '{key}' >> /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys; sleep 5; done &\n"
    )


class Shell:
    """SSH до карты: напрямую, а если порт закрыт — через прокси Vast."""

    def __init__(self, key, ident):
        self.key, self.ident, self.at = key, ident, None

    def base(self, prog, at):
        port = "-P" if prog == "scp" else "-p"
        opts = "StrictHostKeyChecking=no UserKnownHostsFile=/dev/null LogLevel=ERROR BatchMode=yes ConnectTimeout=12"
        opts += " ServerAliveInterval=15 ServerAliveCountMax=4"
        return [prog, "-i", str(self.key), port, str(at[1]), *(x for o in opts.split() for x in ("-o", o))]

    def ways(self, info):
        direct = ((info.get("ports") or {}) if isinstance(info.get("ports"), dict) else {}).get("22/tcp")
        if direct and info.get("public_ipaddr"):
            yield info["public_ipaddr"].strip(), direct[0]["HostPort"]
        if info.get("ssh_host") and info.get("ssh_port"):
            yield info["ssh_host"], info["ssh_port"]

    def connect(self, minutes=BOOT):
        end, said = time.time() + minutes * 60, None
        while time.time() < end:
            info = api("GET", f"instances/{self.ident}/").get("instances") or {}
            info = info[0] if isinstance(info, list) and info else info
            state = info.get("actual_status") if info else None
            if state != said:
                said = state
                print(f"  · карта {self.ident}: {state} {info.get('status_msg') or ''}".rstrip(), flush=True)
            if state in ("exited", "unknown", "offline"):
                raise RefusedError(f"карта {self.ident} не поднялась: {state}")
            if state == "running":
                for at in self.ways(info):
                    test = subprocess.run(
                        [*self.base("ssh", at), f"root@{at[0]}", "true"], capture_output=True, check=False
                    )
                    if test.returncode == 0:
                        self.at = at
                        return
            time.sleep(10)
        raise RefusedError(f"карта {self.ident} не пустила по SSH за {minutes} мин")

    def run(self, command, timeout=60):
        """→ (код, вывод); обрыв связи — код 255, а не падение: карта продолжает работать без нас."""
        try:
            got = subprocess.run(
                [*self.base("ssh", self.at), f"root@{self.at[0]}", command],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 255, ""
        return got.returncode, got.stdout

    def put(self, path, to):
        subprocess.run(
            [*self.base("scp", self.at), str(path), f"root@{self.at[0]}:{to}"], check=True, timeout=600
        )

    def take(self, path, to):
        subprocess.run(
            [*self.base("scp", self.at), f"root@{self.at[0]}:{path}", str(to)], check=True, timeout=900
        )


REMOTE = """#!/bin/bash
# На карте: библиотеки → веса → обучение. Код конца — в done.
export PATH=/opt/conda/bin:$PATH PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/work
(
  set -e
  python3 -c "import sys, torch; print('  · python', sys.version.split()[0], '· torch', torch.__version__)"
  echo "▶ зависимости: NVIDIA NeMo AutoModel и быстрое ядро для Dory"
  python3 -m pip install -q --root-user-action=ignore "$(ls ./nemo_automodel-*.whl)[fla]" peft bitsandbytes
  if [ -n "$REHEARSAL" ]; then
    echo "▶ репетиция без видеокарты: библиотеки, настоящий токенизатор, все примеры"
    python3 -m saltic_coder.dory --data data --out out --compiler - --rehearse
    exit 0
  fi
  echo "▶ веса Dory с Hugging Face"
  python3 -c "from huggingface_hub import snapshot_download as d; print('  ·', d('nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16', allow_patterns=['*.json','*.safetensors','*.jinja']))"
  chmod +x saltic/bootstrap/saltic
  python3 -m saltic_coder.dory --data data --out out --compiler "$PWD/saltic/bootstrap/saltic" --saltic-home "$PWD/saltic" TRAIN_ARGS
)
echo $? > done
"""


def parcel(work, train_args):
    """Всё для карты одним архивом: код, язык с компилятором, готовые данные, собранный пакет NVIDIA."""
    script = work / "remote.sh"
    script.write_text(REMOTE.replace("TRAIN_ARGS", train_args), encoding="utf-8")
    path = work / "parcel.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        clean = lambda i: None if {".git", "__pycache__"} & set(Path(i.name).parts) else i  # noqa: E731
        tar.add(launch.ROOT / "saltic_coder", "saltic_coder", filter=clean)
        tar.add(work / "saltic", "saltic", filter=clean)
        tar.add(work / "data", "data")
        tar.add(script, "remote.sh")
        for wheel in work.glob("nemo_automodel-*.whl"):
            tar.add(wheel, wheel.name)
    print(f"  · посылка для карты: {path.stat().st_size / 2**20:.0f} МБ", flush=True)
    return path


def rent(found, key, seconds, tries=3):
    """Арендовать первую карту, которая поднимется и пустит нас. → (номер, Shell, цена часа, начало)."""
    public = Path(f"{key}.pub").read_text(encoding="utf-8").strip()
    for offer in found[:tries]:
        body = {
            "image": IMAGE,
            "label": LABEL,
            "disk": 60,
            "runtype": "ssh_direct",
            "target_state": "running",
            "cancel_unavail": True,
            "onstart": onstart(public, seconds),
        }
        born = time.time()
        try:
            ident = api("PUT", f"asks/{offer['id']}/", body)["new_contract"]
        except RefusedError as e:
            print(f"  · {e}", flush=True)
            for lost in mine():  # ответ потерялся, а карта могла и достаться: не оставляем её тикать
                destroy(lost["id"])
            continue
        print(f"  · взяли {offer['gpu_name']} за ${offer['dph_total']:.2f}/ч, карта {ident}", flush=True)
        try:
            try:
                api("POST", f"instances/{ident}/ssh/", {"ssh_key": public})
            except RefusedError as e:  # ключ карта положит и сама, из onstart
                print(f"  · {e}", flush=True)
            shell = Shell(key, ident)
            shell.connect()
            return ident, shell, offer, born
        except BaseException as e:
            destroy(ident)
            if not isinstance(e, RefusedError):
                raise
            print(f"  · {e}; пробую следующую", flush=True)
    raise RefusedError("ни одна карта не поднялась")


def follow(shell, progress, death):
    """Ждать конца на карте, показывая лог. → (код или None, лог)."""
    log, code = "", None
    while time.time() < death - SPARE * 60:
        ok, text = shell.run("cat /root/work/live.log; echo; echo '#done' $(cat /root/work/done 2>/dev/null)")
        if ok == 0 and "#done" in text:
            fresh, _, tail = text.rpartition("#done")
            print(fresh[len(log) :].rstrip("\n"), end="\n" if len(fresh) > len(log) else "", flush=True)
            log = fresh
            progress("running", log)
            if tail.strip():
                code = int(tail)
                break
        time.sleep(20)
    return code, log


def collect(shell, out):
    """Адаптер и баллы с карты; чего нет — того нет: обрыв на бенче не должен стоить нам адаптера."""
    shell.run(f"cd /root/work/out && tar cf /root/out.tar $(ls -d {' '.join(KEEP)} 2>/dev/null)", timeout=180)
    shell.take("/root/out.tar", out / "out.tar")
    with tarfile.open(out / "out.tar") as tar:
        tar.extractall(out, filter="data")
    (out / "out.tar").unlink()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, help="папка с saltic/, data/ и пакетом nemo_automodel")
    ap.add_argument("--out", type=Path, default=Path("vast-out"))
    ap.add_argument("--train-args", default="")
    ap.add_argument("--model-version", default="0.1")
    ap.add_argument(
        "--max-hour", type=float, default=CONFIG["vast"]["max_hour"], help="дороже за час не брать, $"
    )
    ap.add_argument(
        "--max-usd", type=float, default=CONFIG["vast"]["max_usd"], help="больше за прогон не тратить, $"
    )
    ap.add_argument("--max-minutes", type=float, default=CONFIG["vast"]["max_minutes"])
    ap.add_argument("--pack", action="store_true", help="только собрать посылку в --work: для репетиции")
    ap.add_argument("--look", action="store_true", help="только показать карты и цены, ничего не арендуя")
    ap.add_argument("--cleanup", action="store_true", help="уничтожить всё, что осталось с нашей меткой")
    a = ap.parse_args(argv)
    if a.pack:
        parcel(a.work, a.train_args)
        return
    if not os.environ.get("VAST_API_KEY"):
        sys.exit("::error::нет ключа Vast в секретах репозитория (VAST_API_KEY)")
    if a.cleanup:
        left = [destroy(i["id"]) for i in mine()]
        print(f"уборка: карт осталось было {len(left)}", flush=True)
        sys.exit(0 if all(left) else 1)
    if mine():
        sys.exit("::error::наша карта на Vast уже работает — вторую не беру")
    credit = api("GET", "users/current/").get("credit")
    print(f"на счету Vast: ${credit:.2f}" if credit is not None else "баланс Vast не показан", flush=True)
    found = offers(a.max_hour)
    if a.look:
        return
    if not found:
        sys.exit(f"::error::подходящих карт дешевле ${a.max_hour}/ч сейчас нет")
    budget = min(a.max_usd, credit - 0.15) if credit is not None else a.max_usd
    minutes = min(a.max_minutes, budget / found[0]["dph_total"] * 60)
    if minutes < 45:
        sys.exit(f"::error::денег хватает только на {minutes:.0f} мин карты — прогон не поместится")

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    path = parcel(a.work, a.train_args)
    key = a.work / "key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", LABEL, "-f", str(key)], check=True)
    name = f"Saltic Coder · dory-2.0-4b {card.label(a.model_version)}"
    progress = Purse(f"saltic-coder: Dory на Vast.ai, {card.label(a.model_version)}", name=name)
    progress.limit = budget
    ident, code, log, trouble = None, None, "", ""
    try:
        # цена следующих карт в списке может быть выше: время жизни считаем по самой дорогой из трёх
        price = max(o["dph_total"] for o in found[:3])
        minutes = min(minutes, budget / price * 60)
        ident, shell, offer, born = rent(found, key, minutes * 60)
        progress.hour, progress.born = offer["dph_total"], born
        progress.event(
            f"🚀 Vast: {offer['gpu_name']} за {money(offer['dph_total'])}/ч, не дольше {minutes:.0f} мин"
        )
        shell.run("mkdir -p /root/work")
        shell.put(path, "/root/work/parcel.tar.gz")
        begun, _ = shell.run(
            "cd /root/work && tar xzf parcel.tar.gz && : > live.log && "
            "(nohup setsid bash remote.sh > live.log 2>&1 < /dev/null &)"
        )
        if begun:
            raise RefusedError("обучение на карте не запустилось")
        code, log = follow(shell, progress, born + minutes * 60)
        if "ЭТАП 6/6" in log:
            collect(shell, out)
    except (RefusedError, OSError, subprocess.SubprocessError, tarfile.TarError) as e:
        trouble = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"::error::{trouble}", flush=True)
    finally:
        if ident:
            destroy(ident)
            spent = (time.time() - born) / 3600 * offer["dph_total"]
            progress.spent = spent
            print(f"карта работала {(time.time() - born) / 60:.0f} мин, примерно ${spent:.2f}", flush=True)
        key.unlink(missing_ok=True)
    (out / "vast.log").write_text(log, encoding="utf-8")
    progress("complete" if code == 0 else "error", log, force=True)
    seen = launch.summary(out)
    for when, s in seen.items():
        print(f"::notice::бенч {when}: {json.dumps(s, ensure_ascii=False)}", flush=True)
    if not (out / "lora" / "adapter_model.safetensors").exists():
        why = trouble or ("время вышло" if code is None else f"код {code}")
        progress.close(ok=False, text=f"Dory до адаптера не дошла: {why}")
        sys.exit(1)
    tag = launch.release_tag(a.model_version)
    full = f"{NAME}-{card.label(a.model_version)}"
    label = f"Dory 2.0 4B на Vast: {json.dumps(seen.get('after', {}), ensure_ascii=False)}"
    hub = launch.to_hub(
        out, label, full, tag=tag, want=[f"{full}-lora/adapter_model.safetensors"], hf_repo=REPO
    )
    repo, lost = hub or (None, ["всё"])
    after = seen.get("after")
    text = (
        f"решено {after['solved']} из {after['tasks']}, код собрался в {after['compile_rate']:.0%} попыток"
        if after
        else "адаптер цел, но бенч после обучения не успел"
    )
    good = bool(after) and not lost
    progress.close(
        ok=good, text=f"{text}\n{f'https://huggingface.co/{repo}' if repo else 'на Hugging Face не легло'}"
    )
    shutil.rmtree(out / "lora", ignore_errors=repo is not None)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
