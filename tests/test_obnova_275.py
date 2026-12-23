"""Patch 275: 14.12 10:52 cyklus zastal s „katalóg vyčerpaný“, hoci d2/forma0 nemala ani jedno kolo - neoverené
potvrdenie zahodilo diagnostiku (základ sa nezmenil) a bez nej výber videl len starý tvar otázok."""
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


def _zavri(q):
    H._append(H.ROZ, {"otazka": q, "stav": "zavreta", "kto": "dohlad", "preco": "t", "kedy": H._now()})


def test_bez_diagnostiky_nikdy_katalog(svet):
    st = {"zaklad": "x.pt", "zaklad_id": "z", "diag": None, "diag_zaklad": None}
    for h in O.KATALOG:
        _zavri(O.otazka("z", h["id"]))
    h, cls = O.dalsia_uloha(st)
    assert cls is None                                       # najprv diagnostika, nie katalóg


def test_neoverene_potvrdenie_necha_diagnostiku(svet):
    ops, vol = C.nahradny_svet(svet, zisk=40)
    diag = {"d1/forma1": {"spravne": 100, "n": 150}, "d1/forma0": {"spravne": 120, "n": 150}}
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 1, "prijate": [], "stav": "bezi", "diag": diag, "diag_zaklad": O.KMEN})
    for h in O.KATALOG[1:]:
        _zavri(O.otazka("kmen", h["id"]))
    lamp = ops["lampy"]
    n = {"i": 0}

    def lamp2(path, items, dev):                             # prvé meranie prejde, potvrdenie nie
        if items and items[0]["prompt"].startswith("h-"):
            n["i"] += 1
            if n["i"] > 2:
                return "1" * 100 + "0" * (len(items) - 100)
        return lamp(path, items, dev)
    ops["lampy"] = lamp2
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["potvrdenie"] == "neoverene"
    st = O.stav()
    assert st["zaklad"] == O.KMEN and st["diag_zaklad"] == O.KMEN    # základ sa nezmenil -> diagnostika ostáva
    r2 = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r2["stav"] != "katalog" and r2["otazka"] == O.otazka("kmen", "H1-opakovanie", ("d1", 0))


def test_katalog_bez_diagnostiky_pokracuje_diagnostikou(svet):
    ops, vol = C.nahradny_svet(svet, zisk=0)
    for h in O.KATALOG:
        _zavri(O.otazka("kmen", h["id"]))
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 5, "prijate": [], "stav": "katalog", "preco": "x",
            "diag": None, "diag_zaklad": None, "legacy": {"zaklad": O.KMEN, "trieda": ["d1", 1]}})
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert vol[0] == "diagnostika" and r["otazka"] == O.otazka("kmen", "H1-opakovanie", ("d1", 0))


def test_sonda_s36():
    r = C.sonda_katalogu()["S36_obnova_katalog_diag"]
    assert r["presla"], r
    assert "S36_obnova_katalog_diag" in C.SONDY
