"""Обучение Dory на домашней видеокарте: сохранение с продолжением и инструкция (ZEP-429)."""

from pathlib import Path

import pytest

from saltic_coder import vast

HOME = Path(__file__).resolve().parents[1] / "home"


def test_same_image_as_on_vast():
    # Given образ один на все карты, When он меняется в vast.py, Then инструкция не отстаёт молча.
    for name in ("README.md", "dory.ps1"):
        assert (HOME / name).read_text(encoding="utf-8").count(vast.IMAGE) == 1
    script = (HOME / "dory.sh").read_bytes()
    assert b"\r" not in script and b"--keep" in script


def test_point_brings_back_weights_and_optimizer(tmp_path):
    torch = pytest.importorskip("torch")
    from saltic_coder import dory  # noqa: PLC0415

    def fresh():
        p = torch.nn.Parameter(torch.ones(3))
        return [p], torch.optim.AdamW([p], lr=0.1)

    def step(lora, optimizer):
        (lora[0] ** 2).sum().backward()
        optimizer.step()
        optimizer.zero_grad()

    path = tmp_path / "point.pt"
    lora, optimizer = fresh()
    step(lora, optimizer)
    dory.save_point(path, lora, optimizer, step=1)
    step(lora, optimizer)
    back, again = fresh()
    assert dory.load_point(path, back, again) == {"step": 1}
    step(back, again)
    assert torch.equal(back[0], lora[0])
    assert list(tmp_path.iterdir()) == [path]


def test_kin_card_speaks_only_about_its_own_model():
    # Given бенчи двух версий Granite, When карточка собирается, Then имена, ссылки и строки — её, а не Gemma.
    hub = pytest.importorskip("saltic_coder.hub")
    task = {"id": "r1-gcd", "rung": 1, "n": 4, "compiled": 4, "passed": 2}
    found = {"full-v0.1": {"tasks": [{**task, "passed": 0}]}, "full-v0.2": {"tasks": [task]}}
    links = "https://huggingface.co/z/saltic-coder-granite-4.2-3b"
    text = hub.kin_card("granite-4.2-3b", links, found)
    assert "{{" not in text and "gemma4-e2b" not in text
    assert "saltic-coder-granite-4.2-3b-full-v0.2.BF16.gguf" in text and "full-v0.1.BF16" not in text
    assert "| full-v0.2 | самообучение" in text and "`gcd` 0 → 2" in text
    assert f"{links}/tree/full-v0.1" in text and f"{links}/resolve/main/charts/" in text
    # прогон дописал строку новой версии — повторная выкладка её не теряет
    run = hub.card.upsert(text, "| full-v0.3 | авто | 1 / 1 | 1 % | 1 % |")
    assert "| full-v0.3 | авто" in hub.kin_card("granite-4.2-3b", links, found, run)


def test_every_model_keeps_only_newest_version_in_main():
    # Given в main Granite четыре версии, When уборка, Then лишнее — прошлые версии из тегов; чужое имя не трогаем.
    hub = pytest.importorskip("saltic_coder.hub")
    p = "saltic-coder-granite-4.2-3b-"
    past = [f"{p}{v}{t}" for v in ("v0.1", "v0.2", "full-v0.1") for t in (".BF16.gguf", "-lora/a.json")]
    fresh = [f"{p}full-v0.2.BF16.gguf", f"{p}full-v0.2-lora/a.json", "README.md", "bench/v0.1.json"]
    assert sorted(hub.stale(past + fresh, "full-v0.2", lambda _v: set(past), p)) == sorted(past)
    assert hub.stale(past + fresh, "full-v0.2", lambda _v: set(), p) == []  # в тегах нет — остаётся
    assert hub.stale(past + fresh, "full-v0.2", lambda _v: set(past)) == []
