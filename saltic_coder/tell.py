"""Событие GitHub — в Телеграм (ZEP-193): python -m saltic_coder.tell. Зовёт .github/workflows/telegram.yml."""

import json
import os
import sys
from pathlib import Path

from saltic_coder import launch


def describe(name, event):
    """Текст о событии или None, если писать не о чем. Из CI — только красный: зелёный — это норма."""
    if name == "push":
        commits = event.get("commits") or []
        if event.get("deleted") or not commits:
            return None
        branch = event["ref"].removeprefix("refs/heads/")
        lines = [f"• {c['message'].splitlines()[0]}" for c in commits[-5:]]
        more = [f"и ещё {len(commits) - 5}"] if len(commits) > 5 else []
        return "\n".join([f"⬆️ GitHub, ветка {branch}:", *lines, *more, event["compare"]])
    if name == "workflow_run":
        run = event["workflow_run"]
        ok = run["conclusion"] == "success"
        if run["conclusion"] not in ("success", "failure", "timed_out"):
            return None
        if run["name"] == "ci":
            return (
                None if ok else f"❌ проверка кода не прошла, ветка {run['head_branch']}\n{run['html_url']}"
            )
        return (
            f"{'🤗' if ok else '❌'} Hugging Face: {'порядок наведён' if ok else 'сбой'}\n{run['html_url']}"
        )
    return None


def main(env=os.environ):
    event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    text = describe(env["GITHUB_EVENT_NAME"], event)
    if not text or not env.get("TELEGRAM_BOT_TOKEN") or not env.get("TELEGRAM_CHAT_ID"):
        print("Телеграм: писать не о чем или нет секретов", flush=True)
        return 0
    return 0 if launch.telegram(text, env, silent=text[0] != "❌") else 1  # видно, что бот не достучался


if __name__ == "__main__":
    sys.exit(main())
