"""Vast.ai: деньги не утекают — карта уничтожается при любом конце, дорогие и чужие не берём (ZEP-429)."""

import pytest

from saltic_coder import vast

OFFERS = [
    {"id": 1, "gpu_name": "A100 SXM4", "dph_total": 0.9},
    {"id": 2, "gpu_name": "H100 SXM", "dph_total": 2.4},
    {"id": 3, "gpu_name": "H100_SXM", "dph_total": 2.1},
    {"id": 4, "gpu_name": "H100 SXM", "dph_total": 1.9, "inet_down_cost": 0.05},
    {"id": 5, "gpu_name": "RTX 6000Ada", "dph_total": 0.5},
    {"id": 6, "gpu_name": "H100 SXM", "dph_total": 9.0},
]


def test_choose_prefers_fast_then_price():
    # Given разные карты, When потолок $2.6, Then H100 подешевле первой; платный трафик и чужие типы мимо.
    assert [o["id"] for o in vast.choose(OFFERS, 2.6)] == [3, 2, 1]


@pytest.fixture
def cloud(monkeypatch, tmp_path):
    """Поддельный Vast: помнит живые карты и всё, что у него просили."""
    alive, asked = {}, []

    def api(method, path, body=None, tries=4):
        asked.append((method, path))
        if method == "PUT":
            ident = 100 + len(asked)
            alive[ident] = {"id": ident, "label": body["label"], "actual_status": "running"}
            return {"new_contract": ident}
        if method == "DELETE":
            alive.pop(int(path.split("/")[1]), None)
            return {}
        if path == "instances/":
            return {"instances": list(alive.values())}
        return {}

    monkeypatch.setattr(vast, "api", api)
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)
    (tmp_path / "key.pub").write_text("ssh-ed25519 AAAA saltic-coder")
    return alive, asked, tmp_path / "key"


def test_rent_destroys_cards_that_do_not_start(cloud, monkeypatch):
    # Given карты не пускают по SSH, When аренда, Then пробуем три, все уничтожены, наверх — отказ.
    alive, asked, key = cloud

    def closed(self, minutes=0):
        raise vast.RefusedError("не пустила")

    monkeypatch.setattr(vast.Shell, "connect", closed)
    with pytest.raises(vast.RefusedError):
        vast.rent(vast.choose(OFFERS, 2.6), key, 60)
    assert not alive and sum(m == "PUT" for m, _ in asked) == 3


def test_cleanup_touches_only_our_label(cloud, monkeypatch):
    # Given наша карта и чужая, When уборка, Then уничтожена только наша.
    alive, _, _ = cloud
    alive[1] = {"id": 1, "label": vast.LABEL}
    alive[2] = {"id": 2, "label": "другая работа"}
    monkeypatch.setenv("VAST_API_KEY", "x")
    with pytest.raises(SystemExit) as end:
        vast.main(["--cleanup"])
    assert end.value.code == 0 and list(alive) == [2]


def test_onstart_fits_and_carries_the_bomb():
    # Given ключ и срок, Then скрипт короче лимита Vast (4048), самоуничтожение — рабочий Python.
    text = vast.onstart("ssh-ed25519 " + "A" * 68 + " saltic-coder", 3600)
    bomb = text.split("<<'END'\n")[1].split("\nEND")[0]
    assert len(text) < 4048 and "time.sleep(3600)" in bomb
    compile(bomb, "bomb.py", "exec")


def test_every_message_ends_with_money(monkeypatch):
    # Given карта за $1.10/ч работает полчаса, When сводка, Then в конце остаток, трата и потолок;
    # Vast молчит — сводка уходит без остатка; карты уже нет — трата не растёт.
    said = []
    monkeypatch.setattr(vast.launch, "telegram", lambda text, *a, **k: said.append(text))
    monkeypatch.setattr(vast, "api", lambda *a, **k: {"credit": 2.41})
    p = vast.Purse("Dory", env={})
    p.limit, p.hour, p.born = 1.95, 1.10, vast.time.time() - 1800
    p.event("проверка")
    assert said[-1] == "проверка\nVast: на счету $2,41, прогон уже съел $0,55, потолок $1,95"

    def down(*a, **k):
        raise vast.RefusedError("нет связи")

    monkeypatch.setattr(vast, "api", down)
    p.spent = 0.85
    p.event("итог")
    assert said[-1] == "итог\nVast: прогон уже съел $0,85, потолок $1,95"
