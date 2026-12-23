"""Patch 267 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“): po vyčerpaní katalógu na slabine cyklus prejde na ďalšiu
triedu (vlastné otázky obnova:<základ>:<hyp>:<hĺbka>f<forma>); staré otázky slabiny platia ďalej."""
import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O
from evo.engine import plan as P

VOLNE = (lambda: (object(), ""))
CERT_OK = (lambda: [])
VAL_OK = (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
DIAG = {"d1/forma1": {"spravne": 132, "n": 150}, "d1/forma0": {"spravne": 125, "n": 150}}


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


def _zavri(q):
    H._append(H.ROZ, {"otazka": q, "stav": "zavreta", "kto": "dohlad", "preco": "test", "kedy": H._now()})


def test_poradie_tried():
    assert O.triedy_podla_slabiny(DIAG) == [("d1", 0), ("d1", 1)]


def test_skutocny_stav_9a71a8a9_po_h5_ide_na_d1f1(svet):
    st = {"zaklad": "x.pt", "zaklad_id": "9a71a8a9", "kolo": 7, "prijate": [], "stav": "bezi", "diag": DIAG, "diag_zaklad": "x.pt"}
    for h in O.KATALOG[:4]:
        _zavri(O.otazka("9a71a8a9", h["id"]))
    h, cls = O.dalsia_uloha(st)
    assert h["id"] == "H5-chyby" and cls == ("d1", 0) and O.otazka_triedy(st, h["id"], cls) == "obnova:9a71a8a9:H5-chyby"
    _zavri("obnova:9a71a8a9:H5-chyby")
    h, cls = O.dalsia_uloha(st)
    assert h["id"] == "H6-vzor" and cls == ("d1", 0)                    # patch 268: H6 na tej istej triede
    _zavri("obnova:9a71a8a9:H6-vzor")
    h, cls = O.dalsia_uloha(st)
    assert h["id"] == "H1-opakovanie" and cls == ("d1", 1)
    assert O.otazka_triedy(st, h["id"], cls) == "obnova:9a71a8a9:H1-opakovanie:d1f1"


def test_vsetky_triedy_vycerpane_katalog(svet):
    ops, vol = C.nahradny_svet(svet)
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi",
            "diag": {"d1/forma1": {"spravne": 100, "n": 150}, "d1/forma0": {"spravne": 120, "n": 150}}, "diag_zaklad": O.KMEN})
    for h in O.KATALOG:
        _zavri(O.otazka("kmen", h["id"]))
        _zavri(O.otazka("kmen", h["id"], ("d1", 0)))
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] == "katalog" and vol == []


def test_nova_zakladna_najprv_diagnostika(svet):
    ops, vol = C.nahradny_svet(svet, zisk=0)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert vol[0] == "diagnostika" and r["otazka"] == "obnova:kmen:H1-opakovanie"
    start = [k for k in O.kola() if k.get("udalost") == "start"][-1]
    assert start["trieda"] == "d1/forma1"


def test_pad_diagnostiky_dvakrat_stop(svet):
    ops, vol = C.nahradny_svet(svet)
    ops["diagnostika"] = lambda z, d: (_ for _ in ()).throw(RuntimeError("pád"))
    assert [O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] for _ in range(3)] == ["pad", "pad", "chyba"]
    assert not any(v.startswith("trening") for v in vol)


def test_sonda_s29():
    r = C.sonda_tried()["S29_obnova_triedy"]
    assert r["presla"], r
    assert "S29_obnova_triedy" in C.SONDY
