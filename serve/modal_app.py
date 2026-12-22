"""Saltic Coder как API на Modal: llama-server с GGUF с Hugging Face, формат OpenAI.

    modal deploy serve/modal_app.py      # делает workflow serve.yml

Адрес — https://<воркспейс>--saltic-coder-serve.modal.run, путь /v1/chat/completions, ключ — заголовок
`Authorization: Bearer <SALTIC_API_KEY>`. Без запросов контейнер засыпает через 5 минут и не стоит
денег; первый запрос после сна ждёт загрузку модели (~30 с; файл кэшируется в томе Modal).
Какой файл — переменная SALTIC_GGUF при деплое (по умолчанию BF16 v0.2).
"""

import os
import subprocess

import modal

REPO = "Zephyr-M/saltic-coder"
GGUF = os.environ.get("SALTIC_GGUF", "saltic-coder-gemma4-e2b-v0.2.BF16.gguf")
# T4 (16 ГБ) Modal даёт без карты оплаты, L4 — только с ней; BF16 (8,7 ГБ) влезает и в T4
GPU = os.environ.get("SALTIC_GPU", "T4")
PORT = 8080

image = modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12").env(
    {"SALTIC_GGUF": GGUF, "LLAMA_CACHE": "/models"}
)
models = modal.Volume.from_name("saltic-coder-models", create_if_missing=True)
app = modal.App("saltic-coder", image=image)


@app.function(
    gpu=GPU,
    volumes={"/models": models},
    secrets=[modal.Secret.from_name("saltic-api")],  # SALTIC_API_KEY — пароль на API
    scaledown_window=300,
    timeout=24 * 3600,
)
@modal.web_server(PORT, startup_timeout=900)
def serve():
    subprocess.Popen(
        [
            "/app/llama-server",
            "--hf-repo",
            REPO,
            "--hf-file",
            os.environ["SALTIC_GGUF"],
            "--host",
            "0.0.0.0",  # внутри контейнера; наружу выпускает Modal
            "--port",
            str(PORT),
            "-ngl",
            "99",
            "-c",
            "8192",
            "--temp",
            "0",
            "--api-key",
            os.environ["SALTIC_API_KEY"],
        ]
    )
