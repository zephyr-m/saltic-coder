"""Kaggle CLI для saltic_coder: вызов, ожидание ноутбука, аннотации GitHub.

Перенесено из Maggot (tools/kaggle_run.py), только то, что нужно обучению.
"""

import subprocess
import sys
import time

USER = "zephyrmuldash"  # владелец ноутбуков и наборов данных Kaggle
ACCELERATOR = "NvidiaTeslaT4"  # видеокарту просим явно: флаг enable_gpu новый CLI не смотрит
POLL = 60  # с между проверками статуса
DONE = ("complete", "error", "cancel")


def _kaggle(*args):
    out = subprocess.run(["kaggle", *args], capture_output=True, text=True, check=False)
    print(out.stdout.strip(), out.stderr.strip(), flush=True)
    if out.returncode:  # ::error:: — аннотация GitHub: видна в проверке PR без логов
        detail = (out.stderr or out.stdout).strip().replace("\n", " ")[:500]
        print(f"::error::kaggle {args[0]} {args[1]}: код {out.returncode}: {detail}", flush=True)
        sys.exit(1)
    return out.stdout


def _wait(kid, end, on_poll=None):
    """Ждать конца ноутбука kid (или срока end); статус в нижнем регистре.

    on_poll(статус, лог) — на каждом опросе (saltic_coder выкладывает ход прогона, ZEP-151)."""
    status = ""
    while time.time() < end:
        time.sleep(POLL)
        status = _kaggle("kernels", "status", kid).lower()
        log = subprocess.run(["kaggle", "kernels", "logs", kid], capture_output=True, text=True, check=False)
        print("  …", " | ".join(log.stdout.strip().splitlines()[-3:]), flush=True)  # ход прогона
        if on_poll:
            on_poll(status, log.stdout)
        if any(d in status for d in DONE):
            break
    return status


def _note(kind, text):
    """Аннотация GitHub (видна в проверке PR без логов); переводы строк — %0A."""
    print(f"::{kind}::" + text.replace("%", "%25").replace("\n", "%0A"), flush=True)
