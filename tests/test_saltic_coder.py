"""saltic_coder (ZEP-151): сбор данных, разбор ответов модели, ноутбук Kaggle.

Сам компилятор Saltic здесь не нужен: эталоны и кривой код бенч проверяет в job saltic
(python -m saltic_coder.bench --self-test).
"""

import base64
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from saltic_coder import bench, brief, card, collect, dashboard, launch, practice, smollm, tell

FILE = """-- wallet — кошелёк: копит сумму.

use io

Wallet = Box {
    total = 1

    skill pay(price) {
        total = total + price
        out total
    }

    skill empty() {
        out total == 0
    }
}
"""


def test_header_is_the_task():
    header, code = collect.split_header(FILE)
    assert header == "wallet — кошелёк: копит сумму."
    assert code.startswith("use io")


def test_skills_found_with_bodies():
    names = [name for name, _, _ in collect.find_skills(FILE)]
    assert names == ["pay", "empty"]


def test_skill_example_has_hole_and_answer():
    name, start, end = collect.find_skills(FILE)[0]
    ex = collect.skill_example("x/wallet.saltic", FILE, name, start, end, 10000)
    asked, answer = (m["content"] for m in ex["messages"])
    assert "<ДОПИШИ>" in asked
    assert "total = total + price" not in asked
    assert "total = total + price" in answer


def test_broken_code_never_reaches_dataset(tmp_path, monkeypatch):
    repo = tmp_path / "saltic"
    for rel in ("soul/ok/wallet.saltic", "soul/checks/errors/bad.saltic", "tests/fixtures/bad.saltic"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(FILE.replace("wallet", rel.split("/")[-2]), encoding="utf-8")
    out = tmp_path / "data"
    monkeypatch.setattr(
        "sys.argv",
        ["collect", "--repos", str(repo), "--out", str(out), "--eval-share", "0", "--programs-repeat", "0"],
    )
    collect.main()
    paths = {
        json.loads(line)["path"] for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert paths == {"saltic/soul/ok/wallet.saltic"}


def test_code_taken_from_fence():
    assert bench.extract_code("вот:\n```saltic\nuse io\n```\nвсё") == "use io\n"
    assert bench.extract_code("use io") == "use io\n"
    # ответ оборвался по длине, закрывающих кавычек нет — компилятор не должен видеть ```
    assert bench.extract_code("```saltic\nuse io\nuse io") == "use io\nuse io\n"


def test_pass_at_k():
    assert bench.pass_at_k(4, 0, 1) == 0.0
    assert bench.pass_at_k(4, 4, 1) == 1.0
    assert bench.pass_at_k(4, 1, 4) == 1.0
    assert abs(bench.pass_at_k(4, 1, 1) - 0.25) < 1e-9


def test_every_task_has_reference():
    for t in bench.load_tasks():
        assert (bench.HERE.parent / t["solution"]).is_file(), t["id"]


def test_kernel_carries_package_and_gpu(tmp_path):
    # Given приватный репозиторий, When собран ноутбук, Then пакет вписан в него архивом, GPU и интернет есть.
    kid = launch.kernel(tmp_path, "--epochs 2")
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    code = (tmp_path / "kaggle_train.py").read_text(encoding="utf-8")
    assert kid == "zephyrmuldash/saltic-coder"
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["kernel_type"] == "script"
    assert "TRAIN_ARGS = '--epochs 2'" in code
    packed = code.split("PACKAGE = '")[1].split("'")[0]
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(packed)), mode="r:gz") as tar:
        names = tar.getnames()
    assert "saltic_coder/train.py" in names and "saltic_coder/programs/tasks.jsonl" in names
    assert not [n for n in names if "__pycache__" in n]


def test_progress_posts_once_then_edits_and_throttles(monkeypatch):
    # Given прогон в Actions, When Kaggle опрашивается каждую минуту, Then одна задача, один комментарий,
    # правка не чаще EVERY; без токена — тишина.
    calls = []

    def api(_self, method, path, body):
        calls.append((method, path))
        return {"number": 9} if path == "issues" else {"id": 77}

    monkeypatch.setattr(launch.Progress, "_api", api)
    env = {"GITHUB_TOKEN": "t", "GITHUB_REPOSITORY": "zephyr-m/saltic-coder", "GITHUB_RUN_ID": "1"}
    p = launch.Progress("ход", env)
    p("running", "шаг 1")
    p("running", "шаг 2")  # раньше EVERY — молчит
    p("complete", "конец", force=True)
    p.close(ok=True)
    assert calls == [
        ("POST", "issues"),
        ("POST", "issues/9/comments"),
        ("PATCH", "issues/comments/77"),
        ("PATCH", "issues/9"),
    ]
    silent = launch.Progress("ход", {})
    silent("running", "лог")
    silent.close(ok=True)
    assert len(calls) == 4


def test_live_log_reopens_while_running(tmp_path, monkeypatch):
    # Given поток --follow закрылся (ноутбук был в очереди), When опрос и прогон ещё идёт, Then поток открыт заново;
    # прогон закончился — заново не открываем.
    opened = []

    class Proc:
        def poll(self):
            return 0

    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **k: opened.append(a[0]) or Proc())
    p = launch.Progress("ход", {})
    p.follow("zephyrmuldash/saltic-coder", tmp_path / "live.log")
    p("kernelworkerstatus.running", "")
    p("kernelworkerstatus.complete", "")
    assert len(opened) == 2
    assert opened[0][-1] == "--follow"


def test_attach_watches_without_push(tmp_path, monkeypatch):
    # Given обучение уже идёт на Kaggle, When launch --attach 2, Then новая версия не пушится, а следим именно
    # за версией 2: без номера Kaggle берёт последнюю, а это может быть отменённая.
    calls = []
    monkeypatch.setattr(launch.kaggle_run, "_kaggle", lambda *a: calls.append(a) or "")
    monkeypatch.setattr(launch.kaggle_run, "_wait", lambda *_a, **_k: "kernelworkerstatus.complete")
    monkeypatch.setattr(launch.Progress, "follow", lambda *_a: None)
    monkeypatch.setattr(launch.subprocess, "run", lambda *_a, **_k: type("R", (), {"stdout": ""})())
    monkeypatch.setattr(launch, "summary", lambda _out: {"after": {"solved": 1}})
    launch.main(["--attach", "2", "--out", str(tmp_path)])
    assert not [c for c in calls if c[:2] == ("kernels", "push")]
    assert ("kernels", "output", "zephyrmuldash/saltic-coder/2") in [c[:3] for c in calls]


def test_live_log_mojibake_is_undone():
    # Given поток Kaggle прочитал UTF-8 как latin-1, When хвост идёт в задачу, Then русский текст читается.
    assert launch.unmangle("шаг 80/557 · осталось".encode().decode("latin-1")) == "шаг 80/557 · осталось"
    assert launch.unmangle("уже нормальный текст") == "уже нормальный текст"
    # управляющие байты Kaggle печатает «шапкой»: так «шаг» и пришёл в задачу на самом деле
    assert launch.unmangle("Ñ^HÐ°Ð³ 90/557 Â· Ð¾Ñ^AÑ^BÐ°Ð»Ð¾Ñ^AÑ^L") == "шаг 90/557 · осталось"
    assert launch.unmangle("x ^H y") == "x ^H y"


def test_programs_do_not_overlap_bench():
    # Given учебные программы (ZEP-152), When их сверяют с бенчем, Then ни задачи, ни решения бенча
    # в них нет: иначе бенч «после» мерил бы зубрёжку, а не умение.
    tasks, programs = bench.load_tasks(), bench.load_tasks(bench.PROGRAMS)
    bench_code = {(bench.HERE.parent / t["solution"]).read_text(encoding="utf-8").strip() for t in tasks}
    assert len(programs) >= 200
    assert len({p["id"] for p in programs}) == len(programs)
    assert not {p["id"] for p in programs} & {t["id"] for t in tasks}
    assert not {p["prompt"] for p in programs} & {t["prompt"] for t in tasks}
    for p in programs:
        code = (bench.HERE.parent / p["solution"]).read_text(encoding="utf-8")
        assert code.strip() not in bench_code, p["id"]
        assert "io.show" in code, p["id"]  # вывод программой, а не out — то, чего модели не хватило


def test_bench_has_two_rungs_without_program_topics():
    # ZEP-173 R1/R3: Given бенч, Then 14 задач ступени 1 и 36 ступени 2, и ни одна тема (имя без r1-/r2-)
    # не совпадает с учебной программой.
    tasks = bench.load_tasks()
    assert len(bench.load_tasks(rung=1)) == 14 and len(bench.load_tasks(rung=2)) == 36
    programs = {p["id"] for p in bench.load_tasks(bench.PROGRAMS)}
    assert not {t["id"].split("-", 1)[1] for t in tasks} & programs


def test_bench_summary_by_rung(tmp_path):
    # ZEP-173 R4: Given ответы-эталоны, When бенч прогнан, Then сводка есть отдельно по каждой ступени.
    tasks = tmp_path / "t.jsonl"
    rows = [
        {"id": f"r{g}-x{i}", "rung": g, "prompt": f"{g}{i}", "expected_stdout": "1", "solution": ""}
        for g in (1, 2)
        for i in range(2)
    ]
    tasks.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    bench.judge, real = (lambda code, exp, *a: (True, code.strip() == "ok", "1")), bench.judge
    try:
        summary, _ = bench.run(
            lambda p, n: ["ok" if p.startswith("1") else "no"] * n, "cc", tasks=tasks, log=lambda *_: None
        )
    finally:
        bench.judge = real
    assert summary["by_rung"]["1"]["solved"] == 2 and summary["by_rung"]["2"]["solved"] == 0


def test_program_example_is_bench_shaped():
    # Given учебная программа, When collect делает пример, Then вопрос — как в бенче, ответ — её код.
    ex = collect.program_examples(bench.PROGRAMS)
    first = bench.load_tasks(bench.PROGRAMS)[0]
    assert ex[0]["kind"] == "program"
    assert ex[0]["messages"][0]["content"] == bench.prompt(first)
    code = (bench.HERE.parent / first["solution"]).read_text(encoding="utf-8")
    assert ex[0]["messages"][1]["content"] == collect.fence(code)


def test_kernel_continues_from_lora(tmp_path):
    # Given доучивание, When собран ноутбук, Then набор данных с адаптером подключён, аргументы вписаны.
    launch.kernel(tmp_path, "--skip-bench-before", "--sample 400", launch.DATASET)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    code = (tmp_path / "kaggle_train.py").read_text(encoding="utf-8")
    assert meta["dataset_sources"] == ["zephyrmuldash/saltic-coder-lora"]
    assert "COLLECT_ARGS = '--sample 400'" in code
    assert "FROM_LORA = 'zephyrmuldash/saltic-coder-lora'" in code


def test_upload_lora_takes_only_adapter(tmp_path, monkeypatch):
    # Given вывод версии с адаптером, When адаптер выгружается, Then качается только lora/, набор
    # данных создаётся из его файлов и ждёт готовности Kaggle.
    calls = []

    def fake_kaggle(*args):
        calls.append(args)
        lora = tmp_path / "lora-upload" / "output" / "out" / "lora"
        lora.mkdir(parents=True)
        (lora / "adapter_config.json").write_text("{}", encoding="utf-8")
        (lora / "adapter_model.safetensors").write_bytes(b"w")
        return ""

    def fake_run(cmd, **_kw):
        calls.append(tuple(cmd))
        return launch.subprocess.CompletedProcess(cmd, 0, "ready", "")

    monkeypatch.setattr(launch.kaggle_run, "_kaggle", fake_kaggle)
    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    # набор — свой у каждой версии: общий отдавал ноутбуку адаптер прошлого прогона (ZEP-162)
    sha = launch.hashlib.sha256(b"w").hexdigest()
    assert launch.upload_lora("2", tmp_path / "lora-upload") == (f"{launch.DATASET}-v2", sha)
    assert calls[0][:2] == ("kernels", "output") and "zephyrmuldash/saltic-coder/2" in calls[0]
    assert calls[0][-2:] == ("--file-pattern", "lora/")
    data = tmp_path / "lora-upload" / "dataset"
    assert (data / "adapter_config.json").exists()
    assert (
        json.loads((data / "dataset-metadata.json").read_text(encoding="utf-8"))["id"]
        == f"{launch.DATASET}-v2"
    )
    assert any(c[:3] == ("kaggle", "datasets", "create") for c in calls)


def test_hub_silent_without_token(tmp_path):
    # Given нет HF_TOKEN, When прогон кончился, Then в Hugging Face ничего не идёт и ничего не падает.
    (tmp_path / "gguf").mkdir()
    (tmp_path / "gguf" / "m.Q4_K_M.gguf").write_bytes(b"q")
    assert launch.to_hub(tmp_path, "v", "m", env={}) is None


def test_model_named_by_base_and_version(tmp_path):
    # Given GGUF от Unsloth с именем базы, When выгрузка, Then имя — проект, база и версия адаптера.
    name = launch.model_name("0.2")
    assert name == "saltic-coder-gemma4-e2b-v0.2"
    gguf = tmp_path / "gemma-4-E2B-it.Q4_K_M.gguf"
    assert launch.hub_path(gguf, name) == "saltic-coder-gemma4-e2b-v0.2.Q4_K_M.gguf"
    assert (
        launch.hub_path(tmp_path / "adapter_config.json", name)
        == "saltic-coder-gemma4-e2b-v0.2-lora/adapter_config.json"
    )
    assert launch.PUSHED.findall("Kernel version 5 successfully pushed.") == ["5"]


def test_smollm_chat_same_in_training_and_exam():
    # Given шаблон SmolLM, When текст обучения и вопрос бенча, Then вопрос — начало обучения, ответ сразу за меткой.
    jinja2 = pytest.importorskip("jinja2")
    chat = smollm.prepare(SimpleNamespace(chat_template="родной"))
    assert smollm.is_smollm(chat)
    assert not smollm.is_smollm(SimpleNamespace(chat_template=None))
    render = jinja2.Template(chat.chat_template).render
    ask, answer = (
        {"role": "user", "content": "Сложи числа"},
        {"role": "assistant", "content": "```saltic\n```"},
    )
    exam = render(messages=[ask], add_generation_prompt=True, enable_thinking=False)
    assert exam == f"{smollm.TURNS[0]}Сложи числа<|im_end|>\n{smollm.TURNS[1]}"
    assert render(messages=[ask, answer]) == f"{exam}```saltic\n```<|im_end|>\n"


def test_rival_base_gets_own_name_and_repo():
    # Given другая база в аргументах обучения, When имена, Then своё имя и свой репозиторий, Gemma прежняя.
    args = "--model ibm-granite/granite-4.2-3b --lora-r 64"
    assert launch.model_name("0.1", args) == "saltic-coder-granite-4.2-3b-v0.1"
    assert launch.hub_repo(args) == "saltic-coder-granite-4.2-3b"
    assert launch.hub_repo("--model HuggingFaceTB/SmolLM3-3B") == "saltic-coder-smollm3-3b"  # так ждёт пульт
    for same in ("", "--lora-r 64", "--model unsloth/gemma-4-E2B-it"):
        assert launch.hub_repo(same) == "saltic-coder"
        assert launch.model_name("0.8", same) == "saltic-coder-gemma4-e2b-v0.8"


def test_hub_moves_files_and_dirs():
    # Given файлы со старыми именами, When переименование, Then файл и вся папка адаптера — под новые.
    pytest.importorskip("huggingface_hub")
    from saltic_coder import hub  # noqa: PLC0415 — без huggingface_hub модуль не грузится

    files = ["gemma.gguf", "lora/a.json", "lora/b.bin", "README.md"]
    got = hub.moves(files, [("gemma.gguf", "v0.2.gguf")], [("lora", "v0.2-lora")])
    assert got == [
        ("gemma.gguf", "v0.2.gguf"),
        ("lora/a.json", "v0.2-lora/a.json"),
        ("lora/b.bin", "v0.2-lora/b.bin"),
    ]


def test_grpo_judge_rewards(tmp_path):
    # Given решения разного качества, When судья GRPO оценивает, Then решено — 1, собралось — 0.2, мусор — 0.
    pytest.importorskip("trl")
    from saltic_coder import grpo  # noqa: PLC0415 — без trl модуль не грузится

    j = grpo.Judge("compiler", None, log=lambda _s: None)
    verdicts = {"good": (True, True, ""), "built": (True, False, ""), "bad": (False, False, "")}
    j.score = lambda text, _e, _w, _tests: (
        grpo.REWARD_SOLVED if verdicts[text][1] else (grpo.REWARD_BUILT if verdicts[text][0] else 0.0)
    )
    got = j(None, [[{"content": "good"}], [{"content": "built"}], [{"content": "bad"}]], ["1", "1", "1"])
    assert got == [1.0, 0.2, 0.0]


def test_repairs_do_not_leak_bench():
    # Given задачи на починку, When их сверяют с бенчем, Then каждая — порча учебной программы, не бенча,
    # и в ошибке нет временных путей.
    rows = bench.load_tasks(bench.PROGRAMS.parent / "repairs.jsonl")
    programs = {t["solution"] for t in bench.load_tasks(bench.PROGRAMS)}
    assert rows
    assert all(r["solution"] in programs for r in rows)
    assert not [r for r in rows if "/tmp" in r["prompt"]]


def test_charts_parse_training_and_selfplay(tmp_path):
    # Given строки лога обучения и самообучения, When разбор, Then точки по шагам, повторы — один раз.
    from saltic_coder import charts  # noqa: PLC0415

    log = (
        "  шаг 10/127 (8%) · осталось ~43 мин · loss 0.2302 · сила шага 0.5699\n"
        "  шаг 10/127 (8%) · осталось ~43 мин · loss 0.2302 · сила шага 0.5699\n"
        "  ✔ ПРОВЕРКА на eval · шаг 100/127 (79%) · осталось ~9 мин · eval_loss 0.4126\n"
        "  шаг 29 · осталось ~140 мин · награда 0.175 · разброс 0.3454 · длина 235.1\n"
    )
    got = charts.parse(log)
    assert got["loss"] == [(10, 0.2302)]
    assert got["eval_loss"] == [(100, 0.4126)]
    assert got["награда"] == [(29, 0.175)] and got["длина"] == [(29, 235.1)]
    pytest.importorskip("matplotlib")
    assert charts.draw(got, tmp_path / "c.png", "v").exists()


def test_release_tag_for_every_named_version():
    # Given промежуточная версия, When выгрузка, Then и у неё тег — точка отката (ZEP-192).
    assert launch.release_tag("0.4") == "v0.4"
    assert launch.release_tag("0.4-r64-sft") == "v0.4-r64-sft"
    assert launch.release_tag(None) is None


CARD_TEXT = """# M

## Версии

| версия | что | бенч: решено | pass@1 | собирается |
|---|---|---|---|---|
| база | без обучения | 0 / 14 | 0 % | 0 % |
| **v0.3** | самообучение | **11 / 14** | **57 %** | **86 %** |

## Графики
"""
SUMMARY = {"tasks": 14, "solved": 11, "pass@1": 0.679, "compile_rate": 0.893}


def test_card_row_added_once_then_replaced():
    # Given карточка с таблицей «Версии», When прогон пишет строку дважды, Then строка одна и свежая.
    from saltic_coder import card  # noqa: PLC0415

    once = card.upsert(CARD_TEXT, card.row("0.4-r64-sft", "авто", SUMMARY))
    twice = card.upsert(once, card.row("0.4-r64-sft", "авто 2", SUMMARY))
    got = card.rows(twice)
    assert got[0] == "| v0.4-r64-sft | авто 2 | 11 / 14 | 68 % | 89 % |"
    assert len(got) == 3 and twice.endswith("## Графики\n")


def test_card_from_repo_keeps_rows_written_by_runs():
    # Given на HF есть авто-строка, When hub --card кладёт карточку из репозитория, Then строка остаётся.
    from saltic_coder import card  # noqa: PLC0415

    hub = card.upsert(CARD_TEXT, card.row("0.4", "авто", SUMMARY))
    hub = card.upsert(hub, card.row("0.5", "авто", SUMMARY))
    got = card.rows(card.keep(CARD_TEXT, hub))  # свежие версии сверху
    assert got[0].startswith("| v0.5 |") and got[1].startswith("| v0.4 |")
    assert card.keep(CARD_TEXT, CARD_TEXT) == CARD_TEXT


def test_missing_files_after_upload():
    # Given экспорт Q8 и BF16 или обучение, When в main не всё, Then названо, чего нет.
    from saltic_coder import card  # noqa: PLC0415

    name = "saltic-coder-gemma4-e2b-v0.4"
    export = card.expected(name, "--export-only --quant q8_0,bf16")
    assert card.missing([f"{name}.Q8_0.gguf"], export) == [f"{name}.BF16.gguf"]
    train = card.expected(name, "--grpo-minutes 150")
    assert card.missing([f"{name}.BF16.gguf", f"{name}-lora/adapter_model.safetensors"], train) == []


def test_hub_tags_then_deletes_prefix(monkeypatch):
    pytest.importorskip("huggingface_hub")
    from saltic_coder import hub  # noqa: PLC0415 — без huggingface_hub модуль не грузится

    api = mock.MagicMock()
    api.whoami.return_value = {"name": "Z"}
    api.list_repo_files.return_value = [
        "README.md",
        "saltic-coder-gemma4-e2b-v0.2.Q4_K_M.gguf",
        "saltic-coder-gemma4-e2b-v0.2-lora/adapter_config.json",
        "saltic-coder-gemma4-e2b-v0.3.Q4_K_M.gguf",
        "charts/saltic-coder-gemma4-e2b-v0.2.png",
    ]
    calls = []
    api.create_tag.side_effect = lambda *a, **k: calls.append(("tag", k["tag"]))
    api.create_commit.side_effect = lambda *a, **k: calls.append(("commit", k["operations"]))
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(hub, "HfApi", lambda token: api)
    hub.main(["--tag", "v0.2", "--tag", "v0.3", "--delete-prefix", "saltic-coder-gemma4-e2b-v0.2"])
    assert [c[1] for c in calls[:2]] == ["v0.2", "v0.3"] and calls[2][0] == "commit"
    gone = sorted(op.path_in_repo for op in calls[2][1])
    assert gone == [
        "saltic-coder-gemma4-e2b-v0.2-lora/adapter_config.json",
        "saltic-coder-gemma4-e2b-v0.2.Q4_K_M.gguf",
    ]


def test_hub_moves_tag_writes_row_and_checks_files(tmp_path, monkeypatch):
    # Given тег версии уже есть, When повторная выгрузка, Then тег переезжает, строка в карточке, проверка main.
    hf = pytest.importorskip("huggingface_hub")
    api = mock.MagicMock()
    api.whoami.return_value = {"name": "Z"}
    old_tag = mock.Mock()
    old_tag.name = "v0.4-r64-sft"
    api.list_repo_refs.return_value.tags = [old_tag]
    readme = tmp_path / "README.md"
    readme.write_text(CARD_TEXT, encoding="utf-8")
    api.hf_hub_download.return_value = str(readme)
    api.list_repo_files.return_value = ["m.Q8_0.gguf"]
    monkeypatch.setattr(hf, "HfApi", lambda token: api)
    (tmp_path / "m.Q8_0.gguf").write_bytes(b"q")
    score = {"tasks": [{**bench_of(gcd=1)["tasks"][0], "first_answer": "секрет"}]}
    (tmp_path / "bench_after.json").write_text(json.dumps(score), encoding="utf-8")
    _, lost = launch.to_hub(
        tmp_path,
        "v",
        "m",
        env={"HF_TOKEN": "t"},
        tag="v0.4-r64-sft",
        card_row="| v0.4-r64-sft | a | 1 / 1 | 1 % | 1 % |",
        want=["m.Q8_0.gguf", "m.BF16.gguf"],
    )
    api.delete_tag.assert_called_once_with("Z/saltic-coder", tag="v0.4-r64-sft")
    api.create_tag.assert_called_once_with("Z/saltic-coder", tag="v0.4-r64-sft")
    ops = api.create_commit.call_args.kwargs["operations"]
    assert any(o.path_in_repo == "README.md" for o in ops)
    sent = next(o for o in ops if o.path_in_repo == "bench/v0.4-r64-sft.json")
    assert "секрет" not in Path(sent.path_or_fileobj).read_text(encoding="utf-8")
    assert lost == ["m.BF16.gguf"]
    assert api.create_repo.call_args.kwargs["private"] is False  # закрытую модель не видно в арене


def test_hub_opens_one_model_and_changes_nothing_else(monkeypatch):
    pytest.importorskip("huggingface_hub")
    from saltic_coder import hub  # noqa: PLC0415

    api = mock.MagicMock()
    api.whoami.return_value = {"name": "Z"}
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(hub, "HfApi", lambda token: api)
    hub.main(["--open", "saltic-coder-smollm3-3b"])
    api.update_repo_settings.assert_called_once_with("Z/saltic-coder-smollm3-3b", private=False)
    api.create_commit.assert_not_called()


def bench_of(**passed):
    tasks = [{"id": f"r1-{k}", "rung": 1, "n": 4, "compiled": 4, "passed": v} for k, v in passed.items()]
    return {"tasks": tasks}


def test_card_refreshes_itself_for_new_version():
    # Given бенчи трёх версий, When refresh, Then карточка — о новой, сравнение — с ближайшей прошлой,
    # остальной текст цел, повтор ничего не меняет.
    text = (Path(card.__file__).parent / "MODEL_CARD.md").read_text(encoding="utf-8")
    text = card.upsert(text, card.row("0.6", "авто", SUMMARY))
    all_ = {
        "0.4": bench_of(gcd=4),
        "0.6": bench_of(gcd=1, join=4, enum=0),
        "0.5": bench_of(gcd=3, join=2, enum=0),
    }
    got = card.refresh(text, all_)
    assert "v0.6.BF16.gguf -ngl" in got and "v0.5.BF16.gguf" not in got and "v0.6-lora/`" in got
    assert "  - name: saltic-coder-gemma4-e2b-v0.6\n" in got and "value: 41.7" in got
    assert "**v0.6 против v0.5**, общих задач 3: решено 2 (было 2), pass@1 42 % (было 42 %)" in got
    assert "`join` 2 → 4" in got and "Хуже: `gcd` 3 → 1" in got and "Не решает: `enum`" in got
    assert "/tree/v0.5)" in got and "/tree/v0.6)" not in got
    assert "charts/saltic-coder-gemma4-e2b-v0.4.png" in got  # старые графики и текст не тронуты
    assert card.refresh(got, all_) == got
    assert card.refresh(text, {}) == text


def test_main_keeps_only_newest_version():
    # Given в main три версии, When уборка, Then остаются BF16 и адаптер новой; чего нет в теге — не трогаем.
    hub = pytest.importorskip("saltic_coder.hub")
    p = "saltic-coder-gemma4-e2b-v"
    keep = [f"{p}0.5.BF16.gguf", f"{p}0.5-lora/adapter_config.json", "README.md", "charts/x.png"]
    old = [
        f"{p}0.5.Q4_K_M.gguf",
        f"{p}0.4.BF16.gguf",
        f"{p}0.4-r64-sft-lora/a.json",
        f"{p}0.4-r64-sft.Q8_0.gguf",
    ]
    lone = [f"{p}0.3.Q8_0.gguf"]  # в теге его нет
    tagged = lambda v: set() if v == "0.3" else set(old)  # noqa: E731
    assert sorted(hub.stale(keep + old + lone, "0.5", tagged)) == sorted(old)
    assert hub.stale([*old, *keep[1:]], "0.5", tagged) == []  # BF16 ещё не приехал
    assert hub.stale(keep + old, "0.4", tagged) == []  # пересборка старой версии новую не сносит


def test_full_versions_start_from_zero(tmp_path):
    # Given модель училась в полном размере, When версия full-v0.1, Then имя, тег и порядок — свои, сжатые не мешают.
    hub = pytest.importorskip("saltic_coder.hub")
    name = launch.model_name("full-v0.1")
    assert name == "saltic-coder-gemma4-e2b-full-v0.1"
    assert launch.release_tag("full-v0.1") == "full-v0.1" and card.unlabel("full-v0.1") == "full-v0.1"
    assert sorted(["full-v0.1", "0.10", "0.7", "full-v0.2"], key=card.order) == [
        "0.7",
        "0.10",
        "full-v0.1",
        "full-v0.2",
    ]
    old = "saltic-coder-gemma4-e2b-v0.7.BF16.gguf"
    assert hub.stale([f"{name}.BF16.gguf", f"{name}-lora/a.json", old], "full-v0.1", lambda _v: {old}) == [
        old
    ]
    tasks = [{"id": f"r1-{i}", "rung": 1, "n": 4, "compiled": 4, "passed": i % 2} for i in range(50)]
    for v in ("v0.7", "full-v0.1"):
        (tmp_path / f"{v}.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    assert dashboard.past("Saltic Coder full-v0.1", tmp_path) == []
    assert dashboard.past("Saltic Coder full-v0.2", tmp_path) == [("full-v0.1", 25)]
    assert dashboard.past("Saltic Coder v0.8", tmp_path) == [("v0.7", 25)]
    text = "<!-- auto:compare -->\nстарое\n<!-- /auto:compare -->\n"
    assert "full-v0.1 — первая" in card.refresh(
        text, {"0.7": {"tasks": tasks}, "full-v0.1": {"tasks": tasks}}
    )


def fake_bot(monkeypatch, sent):
    def urlopen(req, timeout):
        sent.append(req)
        return io.BytesIO(b'{"ok": true, "result": {"message_id": 7}}')

    monkeypatch.setattr(launch.urllib.request, "urlopen", urlopen)


GRPO_LOG = """▶ обучение: дальше — 6 этапов
ЭТАП 5/6 · самообучение с компилятором  (с начала 1.0 мин)
  · время: 150 мин; бенч сюда не входит — он проверит итог честно
  · порций самообучения: 8 по ~20 мин, между ними повтор старого
  · порция 1/8 самообучения: 20 мин
  шаг 60 · осталось ~0 мин · награда 1
  · повтор старого: 15 шагов на 120 готовых примерах, шаг обучения 2e-05
  шаг 5/15 (33%) · осталось ~2 мин · loss 0.1
  · порция 2/8 самообучения: 20 мин
  ⚖ судья · партия 61 · задачи a, b · решено 6/8 · собралось 8/8
  шаг 34 · осталось ~10 мин · награда 0.8
"""


def test_brief_shows_whole_path():
    # Given вторая порция, When живое сообщение, Then весь путь списком и доля всего этапа, а не порции.
    text = brief.render("прогон", "running", GRPO_LOG, now=0)
    assert "✅ 4. задачи" in text and "▶️ 5. обучение" in text and "⬜ 6. бенч и файл модели" in text
    assert "23%" in text and "порция 2, пройдено 50%" in text and text.endswith("обновлено в 05:00")
    assert "решено 75%, собралось 100%" in text and "осталось" not in text
    assert brief.position(GRPO_LOG.split("  · порция 2/8", maxsplit=1)[0])[2] == "порция 1, повторяет старое"
    assert "очереди" in brief.render("прогон", "queued", "")
    assert brief.position("▶ сбор данных\n") == (0, None, "сбор данных")


def test_brief_reads_new_lines_and_bench():
    # Given строки, где доля уже написана, и бенч этапа 6, When сводка, Then место в прогоне верное.
    start = GRPO_LOG.split("  · порция 1", maxsplit=1)[0]
    log = start + "  этап 5/6: 31% · порция 4: 70% · шаг 44 · награда 0.5\n"
    assert brief.position(log) == (5, 0.31, "порция 4, пройдено 70%")
    assert (
        "повторяет старое"
        in brief.position(log + "  этап 5/6: 36% · порция 4: 100% · повтор старого · шаг 5/15\n")[2]
    )
    assert (
        "порция 5, пройдено 0%"
        in brief.position(
            log + "  · повтор старого\n  · этап 5/6: 37% · порция 5: 0% · начинаю порцию на 20 мин\n"
        )[2]
    )
    assert "⏭ 2. бенч до обучения — пропущен" in brief.render("x", "", "бенч до обучения — пропуск\n" + log)
    log += "ЭТАП 6/6 · бенч после и сохранение  (с начала 300 мин)\n"
    old = "✓ gcd   pass 3/4  компиляция 4/4\n"
    log += old + "бенч 2/50 · ✗ hello   pass 0/4  компиляция 4/4\n"
    assert brief.position(log) == (6, 0.04, "бенч: задача 2/50, решено 1")
    assert (
        "собирает файл модели"
        in brief.position(log + "  · бенч закончен, адаптер LoRA сохранён; собираю\n")[2]
    )
    assert launch.unmangle('{"stream_name":"stdout","time":1.5,"data":"  Ð¿Ð¾Ð²Ñ^BÐ¾Ñ^@ Ñ^AÑ') == "  повтор с"


def test_brief_shows_growth_by_portion():
    # Given две порции, во второй b вернулась и решена, When живое сообщение, Then виден рост по порциям.
    log = (
        "ЭТАП 5/6 · самообучение с компилятором  (с начала 1.0 мин)\n"
        "⚖ судья · партия 1 · задачи a, b · решено 5/8 · собралось 8/8\n"
        "  · стажировка: всегда решает 1, иногда 1, никогда 0, ещё не видела 3\n"
        "⚖ судья · партия 2 · задачи b, c · решено 8/8 · собралось 8/8\n"
        "  · стажировка: всегда решает 3, иногда 0, никогда 0, ещё не видела 2\n"
    )
    text = brief.render("x", "running", log)
    assert "1. ▓▓▓ 1 (+1)\n2. ▓▓▓▓▓▓▓▓▓▓ 3 (+2)" in text
    assert "теперь 4 из 4: 0 → 1" in text and "решено за порцию: 62% → 100%" in text
    exact = log.replace("ещё не видела 2", "ещё не видела 2 · научилась с повторов 7, за эту порцию 7")
    assert "теперь 4 из 4: 0 → 7" in brief.render("x", "running", exact)


def test_pool_tells_when_a_task_is_learned():
    # Given задача давалась наполовину, When решена всеми попытками, Then строка «научилась» и счёт в сводке.
    rows = [{"id": i} for i in "ab"]
    pool = practice.Pool(rows)
    assert pool.seen("a", 4, 4) is None  # далась сразу — это не рост
    assert pool.seen("b", 2, 4) is None
    pool.report()
    assert pool.seen("b", 4, 4) == "🎓 научилась: b — было 2/4, стало 4/4, показ 2"
    assert "научилась с повторов 1, за эту порцию 1" in pool.report()
    assert "научилась с повторов 1, за эту порцию 0" in pool.report()


BOARD_LOG = (
    "ЭТАП 5/6 · самообучение с компилятором  (с начала 1.0 мин)\n"
    "  · время: 60 мин; бенч сюда не входит\n"
    "  · порция 1/3 самообучения: 20 мин\n"
    "  ⚖ судья · партия 1 · задачи a, b · решено 8/8 · собралось 8/8\n"
    "  шаг 1 · осталось ~10 мин · награда 1 · разброс 0 · длина 100\n"
    "  ⚖ судья · партия 2 · задачи a, b · решено 4/8 · собралось 8/8\n"
    "  шаг 2 · осталось ~1 мин · награда 0.6 · разброс 0.4 · длина 200\n"
    "  · повтор старого: 15 шагов\n"
    "  шаг 5/15 (33%) · осталось ~3 мин · loss 0.2 · сила шага 1\n"
)


def test_dashboard_counts_finished_portions():
    # Given порция и повтор после неё, When началась следующая, Then она на картинке; идущая — ещё нет.
    assert dashboard.portions(BOARD_LOG) == {}
    log = (
        BOARD_LOG + "  · порция 2/3 самообучения: 20 мин\n  шаг 1 · осталось ~9 мин · награда 0.5 · длина 9\n"
    )
    want = {"reward": [1.0, 0.6], "empty": [100, 0], "length": [100.0, 200.0], "replay": [0.2]}
    assert dashboard.portions(log) == {1: want}
    new = log.replace(
        "порция 2/3 самообучения: 20 мин", "этап 5/6: 30% · порция 2: 0% · начинаю порцию на 20 мин"
    )
    assert dashboard.portions(new) == {1: want}
    log += "ЭТАП 6/6 · бенч после и сохранение  (с начала 60 мин)\n"
    assert list(dashboard.portions(log)) == [1, 2]
    assert dashboard.exam(log) is None
    assert dashboard.exam(log + "✓ gcd  pass 3/4\n" * 30 + "✗ hi  pass 0/4\n" * 20) == 30


def test_dashboard_draws_png(tmp_path):
    pytest.importorskip("matplotlib")
    log = BOARD_LOG + "  · порция 2/3 самообучения: 20 мин\n"
    png = dashboard.draw("Saltic Coder v9", log, tmp_path / "b.png")
    assert png.read_bytes().startswith(b"\x89PNG")
    assert dashboard.draw("Saltic Coder v9", BOARD_LOG, tmp_path / "c.png") is None


def test_telegram_sends_new_picture_after_each_portion(monkeypatch, tmp_path):
    # Given прогон идёт, When порция закончилась, Then новая картинка со звуком; ничего не правится и не удаляется.
    calls = []

    def fake(method, body, env=None, photo=None):
        calls.append((method, body.get("caption") or body["text"], body["disable_notification"]))
        return {"result": {}}

    monkeypatch.setattr(launch, "bot", fake)
    monkeypatch.setattr(launch.dashboard, "draw", lambda *a: tmp_path / "x.png")
    progress = launch.Progress("прогон", env={}, name="Saltic Coder v9")
    two = "  · порция 2/3 самообучения: 20 мин\n"
    step = "  шаг 1 · осталось ~5 мин · награда 0.5 · длина 9\n"
    progress("running", BOARD_LOG)
    assert calls == []
    progress("running", BOARD_LOG + two)
    progress("running", BOARD_LOG + two + step)
    assert calls == [("sendPhoto", "🐣 Saltic Coder v9\nпорция 1 закончена, пройдено 40% обучения", False)]
    progress("complete", BOARD_LOG + two + step, force=True)
    progress.close(ok=True, text="решено 30 из 50")
    assert calls[1:] == [("sendPhoto", "✅ Saltic Coder v9\nрешено 30 из 50", False)]
    progress.close(ok=False, text="упал")
    assert calls[2:] == [("sendMessage", "❌ Saltic Coder v9\nупал", False)]


def test_plain_training_tells_stages_and_checks(monkeypatch):
    # Given обычное обучение без порций, When новый этап или проверка, Then по одному сообщению, без повторов.
    told = []
    monkeypatch.setattr(launch, "telegram", lambda text, *a, **k: told.append(text))
    progress = launch.Progress("прогон", env={}, name="Saltic Coder v9")
    log = (
        "ЭТАП 5/6 · обучение  (с начала 8.6 мин)\n  этап 5/6 · шаг 10/752 (1%) · loss 0.8464 · сила шага 2\n"
    )
    progress("running", log)
    progress("running", log)
    assert told == ["▶️ Saltic Coder v9\nЭтап 5 из 6: обучение"]
    log += "  этап 5/6 · шаг 100/752 (13%) · loss 0.4 · сила шага 1\n"
    log += "  ✔ ПРОВЕРКА на eval · этап 5/6 · шаг 100/752 (13%) · eval_loss 0.4540\n"
    progress("running", log)
    progress("running", log)
    assert len(told) == 2
    assert "13%, шаг 100 из 752" in told[1] and "0,454, первая проверка" in told[1]
    log += "  ✔ ПРОВЕРКА на eval · этап 5/6 · шаг 200/752 (27%) · eval_loss 0.4100 ↓ лучше\n"
    progress("running", log)
    assert "0,410, было 0,454, стало лучше" in told[2]
    progress("running", log + "ЭТАП 6/6 · бенч после и сохранение  (с начала 99 мин)\n")
    assert told[3:] == ["▶️ Saltic Coder v9\nЭтап 6 из 6: бенч и файл модели"]


def test_photo_goes_as_multipart(tmp_path):
    png = tmp_path / "x.png"
    png.write_bytes(b"\x89PNG")
    data, kind = launch.multipart({"chat_id": "1", "media": {"type": "photo"}}, png)
    edge = kind.split("boundary=")[1].encode()
    assert data.count(b"--" + edge) == 4 and data.endswith(b"--" + edge + b"--\r\n")
    assert b'name="media"\r\n\r\n{"type": "photo"}' in data and b"\x89PNG\r\n" in data


def test_tell_describes_push_and_red_ci():
    # Given события GitHub, When текст, Then пуш — списком коммитов, зелёный CI — молчим, красный — пишем.
    push = {"ref": "refs/heads/main", "compare": "url", "commits": [{"message": "Правка\n\nтело"}]}
    assert tell.describe("push", push) == "⬆️ GitHub, ветка main:\n• Правка\nurl"
    assert tell.describe("push", {**push, "commits": []}) is None
    run = {"name": "ci", "conclusion": "success", "head_branch": "main", "html_url": "url"}
    assert tell.describe("workflow_run", {"workflow_run": run}) is None
    assert "❌" in tell.describe("workflow_run", {"workflow_run": {**run, "conclusion": "failure"}})
    assert "🤗" in tell.describe("workflow_run", {"workflow_run": {**run, "name": "hub"}})


def test_crash_before_result_is_told(monkeypatch):
    # Given прогон упал до итога, When guarded, Then в Телеграм уходит ❌, а ошибка не глотается.
    told = []
    monkeypatch.setattr(launch, "REPORTED", [])
    monkeypatch.setattr(launch, "telegram", lambda text, *a, **k: told.append(text))
    monkeypatch.setattr(launch, "main", mock.Mock(side_effect=SystemExit(1)))
    with pytest.raises(SystemExit):
        launch.guarded([])
    assert told[0].startswith("❌")


def test_telegram_sends_result_or_stays_silent(monkeypatch):
    # Given бот и чат заданы, When прогон закрыт, Then итог уходит в sendMessage; без них — молчит.
    sent = []
    fake_bot(monkeypatch, sent)
    assert launch.telegram("итог", env={}) is False and not sent
    env = {"TELEGRAM_BOT_TOKEN": "T", "TELEGRAM_CHAT_ID": "42"}
    launch.Progress("прогон", env=env).close(ok=True, text="решено 11/14")
    assert sent[0].full_url == "https://api.telegram.org/botT/sendMessage"
    body = json.loads(sent[0].data)
    assert body["chat_id"] == "42" and body["text"].startswith("✅ прогон\nрешено 11/14")


def test_telegram_retries_after_network_blink(monkeypatch):
    # Given первая попытка сорвалась, When отправка, Then вторая доходит.
    calls = []

    def blink(req, timeout):
        calls.append(req)
        if len(calls) == 1:
            raise launch.urllib.error.URLError("сеть моргнула")
        return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr(launch.urllib.request, "urlopen", blink)
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    assert launch.telegram("итог", env={"TELEGRAM_BOT_TOKEN": "T", "TELEGRAM_CHAT_ID": "1"}) is True
    assert len(calls) == 2


def test_telegram_failure_does_not_break_run(monkeypatch):
    # Given Телеграм недоступен, When отправка, Then прогон не падает.
    def down(req, timeout):
        raise launch.urllib.error.URLError("нет сети")

    monkeypatch.setattr(launch.urllib.request, "urlopen", down)
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    assert launch.telegram("итог", env={"TELEGRAM_BOT_TOKEN": "T", "TELEGRAM_CHAT_ID": "1"}) is False


def test_grpo_prompts_for_other_bases():
    # Given задачи самообучения, When база не Gemma, Then вопрос — строка, а размышления выключены.
    pytest.importorskip("trl")
    from saltic_coder import grpo  # noqa: PLC0415

    ds = grpo.tasks_dataset()
    flat = grpo.plain_prompts(ds)
    assert len(flat) == len(ds) and flat[0]["expected"] == ds[0]["expected"]
    assert flat[0]["prompt"][0]["content"] == ds[0]["prompt"][0]["content"][0]["text"]


def test_grpo_chunks_for_replay():
    # Given 150 мин и повтор каждые 20, When план, Then порции по 20 и хвост; без повтора — одна порция.
    pytest.importorskip("trl")
    from saltic_coder import grpo  # noqa: PLC0415

    assert grpo.chunks(150, 20) == [20, 20, 20, 20, 20, 20, 20, 10]
    assert grpo.chunks(150, 0) == [150]
    assert grpo.chunks(10, 20) == [10]


def test_notebook_refuses_wrong_adapter(tmp_path):
    # Given подключён не тот адаптер, When ноутбук его ищет, Then прогон падает сразу, а не учит чужое.
    src = (launch.ROOT / "saltic_coder" / "kaggle_train.py").read_text(encoding="utf-8")
    nb = {}
    exec(src.removesuffix("main()\n"), nb)  # ноутбук запускает main() при импорте — берём только функции
    (tmp_path / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"old")
    nb["Path"] = lambda _p: tmp_path
    nb["LORA_SHA"] = launch.hashlib.sha256(b"old").hexdigest()
    assert nb["find_lora"]() == tmp_path
    nb["LORA_SHA"] = launch.hashlib.sha256(b"new").hexdigest()
    with pytest.raises(SystemExit, match="не тот адаптер"):
        nb["find_lora"]()


def test_practice_harness_hides_tests_and_drops_own_program():
    # Given ответ модели со своей program(), When сборка, Then её program() нет, тесты — наши, use io есть.
    ready, tasks = practice.load()
    assert len(ready) == 83 and len(tasks) == 931  # 33 готовых и 50 эталонов (ZEP-307)
    row = {"signature": "twice(n)", "task": "Удвой n.", "tests": [{"args": ["2"], "expected": "4"}]}
    answer = 'skill twice(n) {\n    out n * 2\n}\n\nprogram() {\n    io.show("4")\n    out none\n}\n'
    code = practice.program(answer, practice.harness(row))
    assert code.startswith("use io\n") and code.count("program()") == 1 and "@r0 = twice(2)" in code
    assert "2" not in practice.prompt(row) and practice.expected(row) == "4"


def test_practice_pool_keeps_what_teaches():
    # Given счёт по задачам, When pick, Then «иногда» — снова, «всегда» — никогда, «ни разу» — последними.
    rows = [{"id": i, "step": s} for i, s in (("a", 1), ("b", 1), ("c", 1), ("d", 2), ("e", 3))]
    pool = practice.Pool(rows)
    for i, ok in (("a", 4), ("b", 2), ("c", 0)):
        pool.seen(i, ok, 4)
    assert [r["id"] for r in pool.pick(3)] == ["b", "d", "e"]
    assert [r["id"] for r in pool.pick(9)] == ["b", "d", "e", "c"]
    assert "всегда решает 1, иногда 1, никогда 1, ещё не видела 2" in pool.report()


def test_long_run_hands_watch_to_next_job(monkeypatch):
    # Given у job кончилось время, When watch_on, Then новый job следит за той же версией с теми же именами.
    sent = []
    monkeypatch.setattr(
        launch.urllib.request, "urlopen", lambda r, timeout: sent.append(r) or io.BytesIO(b"")
    )
    a = mock.Mock(train_args="--practice", from_version="19", model_version="0.6")
    assert launch.watch_on("21", a, {"GITHUB_REPOSITORY": "z/s", "GITHUB_TOKEN": "T", "TICKET": "7"})
    inputs = json.loads(sent[0].data)["inputs"]
    assert (inputs["attach"], inputs["model_version"], inputs["from_version"]) == ("21", "0.6", "19")
    assert inputs["ticket"] == "7"  # тот же запуск: по номеру его узнаёт пульт


def test_harness_brings_its_own_io():
    # Given навык без use io, When судья собирает программу, Then io подключён под комментарием, а не над ним.
    tests = "\nprogram() {\n}\n"
    assert practice.program("-- идея\n\nskill f(a) {\n}\n", tests).startswith("-- идея\n\nuse io\n\nskill f")
    assert practice.program("use core.str\n\nskill f(a) {\n}\n", tests).startswith("use io\nuse core.str\n")
    assert practice.program("use io\n\nskill f(a) {\n}\n", tests).count("use io") == 1


def test_pool_continues_from_past_run():
    # Given счёт прошлого прогона, When pick, Then сначала «иногда», потом невиданные, нули в конце, выученное — нет.
    rows = [{"id": i, "step": 1} for i in "abcd"]
    state = {
        "a": {"share": 1.0, "looks": 1},
        "b": {"share": 0.0, "looks": 1},
        "c": {"share": 0.5, "looks": 2},
    }
    pool = practice.Pool(rows, state=state | {"нет такой": {"share": 0, "looks": 1}})
    assert [r["id"] for r in pool.pick(9)] == ["c", "d", "b"]
    assert "всегда решает 1, иногда 1, никогда 1, ещё не видела 1" in pool.report()


def test_probe_tasks_are_never_trained_on():
    ready, tasks = practice.load()
    probe, rest = practice.split_probe(tasks)
    assert len(probe) == 60 and len(rest) == len(tasks) - 60
    assert not {r["id"] for r in probe} & {r["id"] for r in [*ready, *rest]}


def test_probe_result_goes_to_telegram_once(monkeypatch, tmp_path):
    told = []
    monkeypatch.setattr(launch, "telegram", lambda text, *a, **k: told.append(text))
    progress = launch.Progress("прогон", env={}, name="Saltic Coder v9")
    line = (
        "  замер · до эталонов: решает 3 из 60 незнакомых задач, удачных попыток 5 из 240, код собрался в 9\n"
    )
    progress("running", line)
    progress("running", line)
    assert len(told) == 1 and "замер до эталонов: решает 3 из 60" in told[0]
    steps = {"до": {"a": [0, 4, 4], "b": [1, 4, 4]}, "после": {"a": [2, 4, 4], "b": [1, 4, 4]}}
    (tmp_path / "probe.json").write_text(json.dumps(steps), encoding="utf-8")
    assert "1 → 2 из 2" in launch.transfer(tmp_path) and launch.transfer(tmp_path / "нет") == ""


def test_checkup_says_when_error_stands_still():
    """ZEP-438: «было 0,38, стало 0,38, лучше» — числа и вывод не спорят, равенство — не «хуже»."""

    def said(was, now):
        line = "  ✔ ПРОВЕРКА на eval · этап 5/6 · шаг {0}/691 ({1}%) · eval_loss {2}\n"
        text = brief.checkup(line.format(500, 72, was) + line.format(600, 87, now))[1]
        return next(x for x in text.splitlines() if "незнакомых" in x)

    start = "Ошибка на незнакомых файлах: "
    assert said("0.3829", "0.3797") == start + "0,380, было 0,383, почти не изменилась"
    assert said("0.3797", "0.3797") == start + "0,380, было 0,380, почти не изменилась"
    assert said("0.3946", "0.3829") == start + "0,383, было 0,395, стало лучше"
    assert said("0.3797", "0.4012") == start + "0,401, было 0,380, стало хуже, возможно, начала зубрить"


def test_exam_score_goes_right_after_bench(monkeypatch):
    # Given поток потерял заголовок этапа 6, When бенч закончен, Then баллы уходят один раз, до файла модели.
    told = []
    monkeypatch.setattr(launch, "telegram", lambda text, *a, **k: told.append(text))
    progress = launch.Progress("прогон", env={}, name="Saltic Coder full-v0.1")
    rungs = {"1": {"tasks": 14, "solved": 10}, "2": {"tasks": 36, "solved": 14}}
    score = {
        "tasks": 50,
        "pass@1": 0.31,
        "pass@4": 0.48,
        "compile_rate": 0.755,
        "solved": 24,
        "by_rung": rungs,
    }
    before = json.dumps({**score, "solved": 0}, indent=2)
    log = f"ЭТАП 2/6 · бенч до обучения  (с начала 1.0 мин)\n{before}\n"
    progress("running", log)
    log += "ЭТАП 5/6 · обучение  (с начала 9.4 мин)\n  этап 5/6 · шаг 690/691 (100%) · loss 0.3\n"
    progress("running", log)
    log += "бенч 1/50 · ✓ r1-hello pass 1/4  компиляция 2/4  согласие 0.25\n"
    progress("running", log)
    assert brief.position(log)[0] == 6 and told[-1].endswith("Этап 6 из 6: бенч и файл модели")
    assert not any("🎓" in t for t in told)
    whole = json.dumps(score, indent=2)
    progress("running", log + whole[:60])  # сводка дописана не до конца
    progress("running", log + whole)
    progress("running", log + whole + "\n  · этап 6/6 · бенч закончен, адаптер LoRA сохранён\n")
    assert [t for t in told if "🎓" in t] == [
        (
            "🎓 Saltic Coder full-v0.1\n"
            "Бенч закончен: решено 24 из 50\n"
            "Лёгкие задачи: 10 из 14, сложные: 14 из 36\n"
            "С первой попытки решает 31%, код собирается в 76% попыток\n"
            "Дальше: файл модели, потом выкладка на Hugging Face"
        )
    ]
