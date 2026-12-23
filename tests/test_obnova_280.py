"""Patch 280 (Tvorca 16.12 18:16 „ano mozes“ na znovuotvorenie H6 a H5 na d2/forma0 základu 35f6d93e): znovu
otvorená otázka sa smie skúsiť znova - veta Tvorcu je nový dôvod pre-commitu."""
import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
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
    monkeypatch.setattr(O, "DIR", tmp_path / "obnova")
    monkeypatch.setattr(O, "STOP", tmp_path / "STOP_OBNOVA")
    H.seed_closed()
    H.reopen(H.OTAZKA_170M, "test")
    return tmp_path


def test_znovu_otvorena_otazka_bezi_znova(svet):
    ops, vol = C.nahradny_svet(svet, zisk=0)
    q = O.otazka("kmen", "H1-opakovanie")
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] == "zlyhanie" and q in H.closed()
    H.reopen(q, "Tvorca: ano mozes")
    assert O.znovu_otvorene(q).startswith(" | znovu otvorené Tvorcom")
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["otazka"] == q and r["stav"] in ("zlyhanie", "uspech")
    assert [v for v in vol if v.startswith("trening")].count("trening:H1-opakovanie") == 2


def test_bez_znovuotvorenia_ziadny_dovetok(svet):
    assert O.znovu_otvorene("obnova:kmen:H9") == ""


def test_sonda_s41():
    r = C.sonda_znovuotvorenia()["S41_obnova_znovuotvorenie"]
    assert r["presla"], r
    assert "S41_obnova_znovuotvorenie" in C.SONDY
