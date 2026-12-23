"""Patch 266 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“): H5 – materiál z vlastných chýb slabej triedy,
pokračovanie cyklu po rozšírení katalógu, pravdivá správa pri páde batérie."""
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
    monkeypatch.setattr(O, "DIR", tmp_path / "obnova")             # patch 271: nikdy nie skutočný kola.jsonl
    monkeypatch.setattr(O, "STOP", tmp_path / "STOP_OBNOVA")
    H.seed_closed()
    H.reopen(H.OTAZKA_170M, "test")
    return tmp_path


def _zavri(zid, ids):
    for i in ids:
        H._append(H.ROZ, {"otazka": O.otazka(zid, i), "stav": "zavreta", "kto": "dohlad", "preco": "test", "kedy": H._now()})


def test_h5_je_posledna_a_jedina_zmena_oproti_h2():
    h2 = next(h for h in O.KATALOG if h["id"] == "H2-lr")
    h5 = next(h for h in O.KATALOG if h["id"] == "H5-chyby")
    assert h5["id"] == "H5-chyby" and h5["chyby"] and h5["zmena"] == "material"
    assert (h5["steps"], h5["lr"], h5["rank"]) == (h2["steps"], h2["lr"], h2["rank"])


def test_pokracovanie_po_katalogu_a_material_chyb(svet):
    ops, vol = C.nahradny_svet(svet, zisk=40, n_chyb=7)
    mats = {}
    t = ops["trening"]
    ops["trening"] = lambda z, out, m, h: (mats.setdefault(h["id"], list(m)), t(z, out, m, h))[1]
    _zavri("kmen", ["H1-opakovanie", "H2-lr", "H3-kroky", "H4-hodnost"])
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 4, "prijate": [], "stav": "katalog", "preco": "x"})
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] == "uspech" and r["potvrdenie"] == "potvrdene"
    assert any("chyby-d1f1" in m for m in mats["H5-chyby"]) and len(mats["H5-chyby"]) == 3
    mc = [k for k in O.kola() if k.get("udalost") == "material_chyb"]
    assert mc and mc[0]["n"] == 7 and mc[0]["trieda"] == "d1/forma1"
    kon = [k for k in O.kola() if k.get("udalost") == "koniec"][-1]
    assert kon["trieda"] == "d1/forma1"


def test_material_chyb_sa_zbiera_raz_na_zaklad_a_triedu(svet):
    ops, vol = C.nahradny_svet(svet, zisk=0, n_chyb=3)
    _zavri("kmen", ["H1-opakovanie", "H2-lr", "H3-kroky", "H4-hodnost"])
    O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert vol.count("chyby:d1/forma1") == 1
    assert O.stav()["stav"] == "bezi"
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")          # patch 268: H5 zavretá -> H6 na tej istej triede, nie katalóg
    assert r["otazka"] == O.otazka("kmen", "H6-vzor")
    assert vol.count("chyby:d1/forma1") == 1


def test_prazdny_material_bez_treningu_dva_pady_stop(svet):
    ops, vol = C.nahradny_svet(svet, n_chyb=0)
    _zavri("kmen", ["H1-opakovanie", "H2-lr", "H3-kroky", "H4-hodnost"])
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 4, "prijate": [], "stav": "katalog", "preco": "x"})
    stavy = [O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] for _ in range(3)]
    assert stavy == ["pad", "pad", "chyba"] and not any(v.startswith("trening") for v in vol)


def test_katalog_bez_novej_hypotezy_ostava_stat(svet):
    ops, vol = C.nahradny_svet(svet)
    _zavri("kmen", [h["id"] for h in O.KATALOG])
    for h in O.KATALOG:                                     # patch 275: katalóg = vyčerpaný na všetkých triedach
        H._append(H.ROZ, {"otazka": O.otazka("kmen", h["id"], ("d1", 0)), "stav": "zavreta", "kto": "dohlad",
                          "preco": "test", "kedy": H._now()})
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 5, "prijate": [], "stav": "katalog", "preco": "x",
            "diag": {"d1/forma1": {"spravne": 100, "n": 150}, "d1/forma0": {"spravne": 120, "n": 150}}, "diag_zaklad": O.KMEN})
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] == "katalog" and vol == []
    assert not any(k.get("udalost") == "obnovenie" for k in O.kola())


def test_text_verdiktu():
    assert O.text_verdiktu({"preco": "kontrola stratila 10 > 9"}, [("a", -9.0), ("b", -7.0)], 0) == \
        "batéria: 2 metrík horšie podľa pravidla (kontrola d0 stratila 0)"
    assert O.text_verdiktu({"preco": "+3/-1 p=0.3"}, [], 1) == "+3/-1 p=0.3"


def test_sonda_s28():
    r = C.sonda_chyb()["S28_obnova_chyby"]
    assert r["presla"], r
    assert "S28_obnova_chyby" in C.SONDY
