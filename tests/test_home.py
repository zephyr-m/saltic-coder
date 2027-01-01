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
