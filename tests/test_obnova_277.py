"""Patch 277 (Tvorca 14.12 14:06 „Ano“): na hĺbke 2 ide H6 hneď po H5 (predpis obnova:poradie-hlbka2), aj na triede
hĺbky 2, ktorá už začala; hĺbka 1 sa nemení."""
import json

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O

DIAG = {"d1/forma1": {"spravne": 139, "n": 150}, "d1/forma0": {"spravne": 138, "n": 150},
        "d2/forma1": {"spravne": 109, "n": 150}, "d2/forma0": {"spravne": 111, "n": 150}}


@pytest.fixture
def svet(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    monkeypatch.setattr(O, "DIR", tmp_path / "obnova")
    H.seed_closed()
    return tmp_path


def _st():
    return {"zaklad": "x.pt", "zaklad_id": "z", "diag": DIAG, "diag_zaklad": "x.pt", "legacy": {"zaklad": "x.pt", "trieda": ["d2", 1]}}


def test_d2_h5_h6_h2(svet):
    H.predpis(O.PORADIE, {"poradie": ["H5-chyby", "H2-lr"]}, "t")
    H.predpis(O.PORADIE_D2, {"poradie": ["H5-chyby", "H6-vzor", "H2-lr"]}, "t")
    ids = [h["id"] for h in O.poradie_katalogu(_st(), ("d2", 0))]
    assert ids == ["H5-chyby", "H6-vzor", "H2-lr", "H1-opakovanie", "H3-kroky", "H4-hodnost"]


def test_aj_zacata_trieda_d2(svet):
    O.DIR.mkdir(parents=True)
    (O.DIR / "kola.jsonl").write_text(json.dumps({"udalost": "start", "otazka": "obnova:z:H5-chyby:d2f0", "kedy": "2000-01-01 00:00"}) + "\n")
    H.predpis(O.PORADIE_D2, {"poradie": ["H5-chyby", "H6-vzor", "H2-lr"]}, "t")
    st = _st()
    H._append(H.ROZ, {"otazka": "obnova:z:H5-chyby:d2f0", "stav": "zavreta", "kto": "dohlad", "preco": "t", "kedy": H._now()})
    for h in O.KATALOG:                                       # d2/forma1 (slabina, starý tvar) vyčerpaná
        H._append(H.ROZ, {"otazka": O.otazka("z", h["id"]), "stav": "zavreta", "kto": "dohlad", "preco": "t", "kedy": H._now()})
    h, cls = O.dalsia_uloha(st)
    assert (h["id"], cls) == ("H6-vzor", ("d2", 0))


def test_hlbka1_bez_zmeny(svet):
    H.predpis(O.PORADIE_D2, {"poradie": ["H5-chyby", "H6-vzor", "H2-lr"]}, "t")
    assert [h["id"] for h in O.poradie_katalogu(_st(), ("d1", 1))] == [h["id"] for h in O.KATALOG]


def test_sonda_s38():
    r = C.sonda_poradia_d2()["S38_obnova_poradie_d2"]
    assert r["presla"], r
    assert "S38_obnova_poradie_d2" in C.SONDY
