"""Patch 269 (Tvorca 13.12 18:42): na ďalšej triede najprv H5, potom H2, potom ostatné v pôvodnom poradí; triedy,
na ktorých kolo začalo pred predpisom, idú pôvodným poradím."""
import json

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O
from evo.engine import plan as P

DIAG = {"d1/forma1": {"spravne": 127, "n": 150}, "d1/forma0": {"spravne": 134, "n": 150}}
PORADIE = ["H5-chyby", "H2-lr"]


@pytest.fixture
def svet(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    monkeypatch.setattr(H, "CERTIFIKAT_KONTROLA", False)
    monkeypatch.setattr(P, "OUTBOX", tmp_path / "outbox")
    for k in ("DIR", "STOP", "RECIPES", "CHALLENGERS", "KMEN_RETAZE"):
        monkeypatch.setattr(O, k, getattr(O, k))
    O.DIR = tmp_path / "obnova"
    H.seed_closed()
    return tmp_path


def _st():
    return {"zaklad": "x.pt", "zaklad_id": "dd918ec7", "kolo": 12, "prijate": [], "stav": "bezi", "diag": DIAG, "diag_zaklad": "x.pt"}


def _zavri(q):
    H._append(H.ROZ, {"otazka": q, "stav": "zavreta", "kto": "dohlad", "preco": "t", "kedy": H._now()})


def _start_pred(q):
    O.DIR.mkdir(parents=True, exist_ok=True)
    with (O.DIR / "kola.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"udalost": "start", "otazka": q, "kedy": "2000-01-01 00:00"}) + "\n")


def test_bez_predpisu_povodne_poradie(svet):
    assert [h["id"] for h in O.poradie_katalogu(_st(), ("d1", 0))] == [h["id"] for h in O.KATALOG]


def test_nova_trieda_h5_h2_potom_ostatne(svet):
    H.predpis(O.PORADIE, {"poradie": PORADIE}, "test")
    ids = [h["id"] for h in O.poradie_katalogu(_st(), ("d1", 0))]
    assert ids == ["H5-chyby", "H2-lr", "H1-opakovanie", "H3-kroky", "H4-hodnost", "H6-vzor"]


def test_ak_h5_neprejde_ide_h2_nie_od_h1(svet):
    H.predpis(O.PORADIE, {"poradie": PORADIE}, "test")
    st = _st()
    for h in O.KATALOG:                                          # d1/forma1 vyčerpaná -> ďalšia trieda d1/forma0
        _zavri(O.otazka("dd918ec7", h["id"]))
    h, cls = O.dalsia_uloha(st)
    assert (h["id"], cls) == ("H5-chyby", ("d1", 0))
    _zavri(O.otazka("dd918ec7", "H5-chyby", ("d1", 0)))
    assert O.dalsia_uloha(st)[0]["id"] == "H2-lr"
    _zavri(O.otazka("dd918ec7", "H2-lr", ("d1", 0)))
    assert O.dalsia_uloha(st)[0]["id"] == "H1-opakovanie"


def test_trieda_zacata_pred_predpisom_ide_povodne(svet):
    _start_pred(O.otazka("dd918ec7", "H1-opakovanie"))           # d1/forma1 je slabina -> starý tvar otázky
    H.predpis(O.PORADIE, {"poradie": PORADIE}, "test")
    st = _st()
    assert [h["id"] for h in O.poradie_katalogu(st, ("d1", 1))] == [h["id"] for h in O.KATALOG]
    assert O.poradie_katalogu(st, ("d1", 0))[0]["id"] == "H5-chyby"
    for hid in ("H1-opakovanie", "H2-lr", "H3-kroky", "H4-hodnost", "H5-chyby"):
        _zavri(O.otazka("dd918ec7", hid))
    assert O.dalsia_uloha(st)[0]["id"] == "H6-vzor" and O.dalsia_uloha(st)[1] == ("d1", 1)


def test_sonda_s31():
    r = C.sonda_poradia()["S31_obnova_poradie"]
    assert r["presla"], r
    assert "S31_obnova_poradie" in C.SONDY
