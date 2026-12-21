#!/usr/bin/env python3
"""Бенч Saltic: задача → код модели → компилятор → запуск → сверка вывода.

Судит только компилятор и вывод программы, человек ничего не оценивает.
На каждую задачу берётся n ответов: считаются pass@1, pass@k, доля
скомпилированных и согласие (самосогласованность) — у какой доли ответов
вывод совпал с самым частым. Высокое согласие при провале — модель уверенно
ошибается; низкое — место трудное, сюда докидывать данные.

Режимы:
  --references                 проверить эталонные решения (санити бенча)
  --url http://localhost:8080/v1  модель через OpenAI-совместимый API
                               (llama.cpp server, Ollama, vLLM)
  из кода: from bench import run; run(generate_fn, ...)  — так зовёт ноутбук
"""
import argparse
import collections
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ANSWER_HINT = "Ответь кодом в одном блоке ```saltic```."
FENCE = re.compile(r"```(?:saltic)?[ \t]*\n(.*?)```", re.S)


def extract_code(text):
    m = FENCE.search(text)
    return (m.group(1) if m else text).strip() + "\n"


def normalize(out):
    return "\n".join(line.rstrip() for line in out.strip().splitlines())


def judge(code, expected, saltic_home, workdir):
    """→ (compiled, passed, stdout_or_error)"""
    src = Path(workdir) / "task.saltic"
    binary = Path(workdir) / "task"
    src.write_text(code, encoding="utf-8")
    if binary.exists():
        binary.unlink()
    try:
        c = subprocess.run([str(Path(saltic_home) / "bootstrap" / "saltic"), str(src), str(binary),
                            "268435456", "x86_64"], cwd=saltic_home, capture_output=True,
                           encoding="utf-8", errors="replace", timeout=120)
    except subprocess.TimeoutExpired:
        return False, False, "compile timeout"
    if c.returncode != 0 or not binary.exists():
        err = "\n".join(l for l in (c.stdout + c.stderr).splitlines()
                        if not l.startswith(("архитектор", "toolchain")))
        return False, False, err[:400]
    try:
        r = subprocess.run([str(binary)], capture_output=True, encoding="utf-8",
                           errors="replace", timeout=10)
    except subprocess.TimeoutExpired:
        return True, False, "run timeout"
    out = normalize(r.stdout)
    return True, out == normalize(expected), out


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


def load_tasks(path, rung=None):
    tasks = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [t for t in tasks if rung is None or t["rung"] == rung]


def run(generate, saltic_home, tasks_path=HERE / "bench" / "tasks.jsonl", n=1, k=1,
        rung=None, report=None, log=print):
    """generate(prompt, n) -> list[str]  (n ответов модели на одну задачу)"""
    tasks = load_tasks(tasks_path, rung)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in tasks:
            answers = generate(t["prompt"] + "\n\n" + ANSWER_HINT, n)
            results = [judge(extract_code(a), t["expected_stdout"], saltic_home, tmp) for a in answers]
            compiled = sum(r[0] for r in results)
            passed = sum(r[1] for r in results)
            outs = [r[2] for r in results if r[0]]
            agree = (collections.Counter(outs).most_common(1)[0][1] / len(results)) if outs else 0.0
            row = {"id": t["id"], "rung": t["rung"], "n": len(results), "compiled": compiled,
                   "passed": passed, "pass@1": passed / len(results),
                   f"pass@{k}": pass_at_k(len(results), passed, k), "agreement": agree,
                   "first_failure": next((r[2] for r in results if not r[1]), None),
                   "first_answer": answers[0] if answers else ""}
            rows.append(row)
            log(f"{'✓' if passed else '✗'} {t['id']:<20} pass {passed}/{len(results)}  "
                f"компиляция {compiled}/{len(results)}  согласие {agree:.2f}")
    total = len(rows) or 1
    summary = {
        "tasks": len(rows),
        "pass@1": sum(r["pass@1"] for r in rows) / total,
        f"pass@{k}": sum(r[f"pass@{k}"] for r in rows) / total,
        "compile_rate": sum(r["compiled"] for r in rows) / max(1, sum(r["n"] for r in rows)),
        "solved": sum(1 for r in rows if r["passed"]),
    }
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps({"summary": summary, "tasks": rows},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, rows


def openai_generator(url, model, temperature, max_tokens):
    import urllib.request

    def generate(prompt, n):
        answers = []
        for _ in range(n):
            body = json.dumps({"model": model, "temperature": temperature, "max_tokens": max_tokens,
                               "messages": [{"role": "user", "content": prompt}]}).encode()
            req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                answers.append(json.load(resp)["choices"][0]["message"]["content"])
        return answers
    return generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saltic-home", default=os.environ.get("SALTIC_HOME", "../saltic"))
    ap.add_argument("--tasks", default=str(HERE / "bench" / "tasks.jsonl"))
    ap.add_argument("--references", action="store_true")
    ap.add_argument("--url")
    ap.add_argument("--model", default="saltic-coder")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--rung", type=int)
    ap.add_argument("--report")
    a = ap.parse_args()

    home = str(Path(a.saltic_home).resolve())
    if a.references:
        by_prompt = {t["prompt"] + "\n\n" + ANSWER_HINT: (HERE / t["solution"]).read_text(encoding="utf-8")
                     for t in load_tasks(a.tasks)}
        summary, _ = run(lambda p, n: [by_prompt[p]] * n, home, a.tasks, 1, 1, a.rung, a.report)
        sys.exit(0 if summary["solved"] == summary["tasks"] else 1)
    if not a.url:
        ap.error("нужен --url или --references")
    gen = openai_generator(a.url, a.model, a.temperature, a.max_tokens)
    run(gen, home, a.tasks, a.n, a.k, a.rung, a.report)


if __name__ == "__main__":
    main()
