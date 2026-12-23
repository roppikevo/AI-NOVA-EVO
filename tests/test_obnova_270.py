"""Patch 270 (Tvorca 13.12 18:42): hlavná trieda sa na ďalšej triede meria na 600 nových úlohách, prah ostáva
(20 zmien, viac ziskov ako strát, p < 0,05), kontrola hĺbky 0 ostáva 300 a najviac 9 strát; potvrdenie rovnako."""
import json

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import meranie as M
from evo.engine import obnova as O
from evo.engine import plan as P

VOLNE = (lambda: (object(), ""))
CERT_OK = (lambda: [])
VAL_OK = (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})


@pytest.fixture
def svet(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    monkeypatch.setattr(H, "CERTIFIKAT_KONTROLA", False)
    monkeypatch.setattr(P, "OUTBOX", tmp_path / "outbox")
    for k in ("DIR", "STOP", "RECIPES", "CHALLENGERS", "KMEN_RETAZE"):
        monkeypatch.setattr(O, k, getattr(O, k))
    monkeypatch.setattr(O, "DIR", tmp_path / "obnova")             # patch 271: nikdy nie skutočný kola.jsonl
    monkeypatch.setattr(O, "STOP", tmp_path / "STOP_OBNOVA")
    H.seed_closed()
    H.reopen(H.OTAZKA_170M, "test")
    return tmp_path


def _svet_so_sadami(svet, zisk):
    ops, vol = C.nahradny_svet(svet, zisk=zisk)
    velkosti = []
    sady = ops["sady"]

    def zaznam(n, cls, seed):
        hl, ko, vit = sady(n, cls, seed)
        velkosti.append(n)
        return hl, ko, vit
    ops["sady"] = zaznam
    return ops, vol, velkosti


def test_bez_predpisu_300(svet):
    ops, vol, vel = _svet_so_sadami(svet, 40)
    O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert vel == [300, 300]                                    # prvé meranie + potvrdenie


def test_s_predpisom_600_kontrola_300_potvrdenie_600(svet):
    H.predpis(O.SADA, {"hlavna": 600, "kontrola": 300}, "test")
    ops, vol, vel = _svet_so_sadami(svet, 40)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert vel == [600, 600] and r["potvrdenie"] == "potvrdene"
    mer = [m for m in M.merania().values() if m.get("beh", "").startswith("obnova:kmen:H1-opakovanie")]
    n = {m["beh"].split(":", 3)[-1]: m["n"] for m in mer}
    assert n["hlavna"] == 600 and n["kontrola"] == 300


def test_prah_sa_nemeni_14_4_neprejde(svet):
    H.predpis(O.SADA, {"hlavna": 600, "kontrola": 300}, "test")
    ops, vol, vel = _svet_so_sadami(svet, 14)                  # 14 ziskov, 0 strát = 14 zmien < 20
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] == "zlyhanie" and vel == [600]


def test_trieda_zacata_pred_predpisom_300(svet):
    assert str(O.DIR).startswith(str(svet))
    O.DIR.mkdir(parents=True, exist_ok=True)
    (O.DIR / "kola.jsonl").write_text(json.dumps({"udalost": "start", "otazka": "obnova:kmen:H0", "kedy": "2000-01-01 00:00"}) + "\n")
    st = {"zaklad": O.KMEN, "zaklad_id": "kmen", "diag": {"d1/forma1": {"spravne": 1, "n": 2}, "d1/forma0": {"spravne": 2, "n": 2}},
          "diag_zaklad": O.KMEN}
    H.predpis(O.SADA, {"hlavna": 600, "kontrola": 300}, "test")
    assert O.n_hlavna(st, ("d1", 1)) == 600
    (O.DIR / "kola.jsonl").write_text(json.dumps({"udalost": "start", "otazka": "obnova:kmen:H2-lr", "kedy": "2000-01-01 00:00"}) + "\n")
    assert O.n_hlavna(st, ("d1", 1)) == 300 and O.n_hlavna(st, ("d1", 0)) == 600


def test_sonda_s32():
    r = C.sonda_sady()["S32_obnova_sada"]
    assert r["presla"], r
    assert "S32_obnova_sada" in C.SONDY
