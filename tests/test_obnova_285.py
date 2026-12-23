"""Patch 285 (Tvorca 19.12.2026 13:54 „Malo by sa automaticky vsetko tocit ked nema nove hypotezy tak stare a
nevyriesene. Nechcem aby sa zastavoval. Hlavne logika a programovanie.“). Testy nikdy nepíšu do skutočného
evo/director/obnova (patch 271)."""
import tempfile
from pathlib import Path

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O

OK = ((lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0}))


@pytest.fixture
def svet():
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX)
    with C.docasna_historia(), tempfile.TemporaryDirectory() as d:
        PL.OUTBOX = Path(d) / "outbox"
        H.reopen(H.OTAZKA_170M, "test")
        ops, vol = C.nahradny_svet(Path(d), zisk=0)
        O.BANKA = O.RECIPES / "qwen4-banka"
        try:
            yield Path(d), ops, vol
        finally:
            O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX = stare


def _navrat():
    H.predpis(O.NAVRAT, {"navrat": "po vyčerpaní katalógu"}, "test")


def _vycerpaj(ops, n=11):
    return [O.kolo(ops, *OK, "cpu") for _ in range(n)]


def test_bez_predpisu_vycerpany_katalog_zastavi_ako_doteraz(svet):
    d, ops, vol = svet
    rs = _vycerpaj(ops, 13)
    assert rs[-1]["stav"] == "katalog"


def test_po_vycerpani_navrat_najprv_slabsia_trieda(svet):
    d, ops, vol = svet
    _navrat()
    rs = _vycerpaj(ops, 13)
    assert not any(":navrat" in str(r.get("otazka")) for r in rs[:12])          # najprv celý katalóg (2 triedy x 6)
    nav = [r for r in rs if ":navrat" in str(r.get("otazka"))]
    assert nav and nav[0]["otazka"] == "obnova:kmen:H1-opakovanie:navrat1" and nav[0]["stav"] == "zlyhanie"
    assert O.stav()["stav"] == "bezi"
    pc = [p for p in H._read(H.PRE) if p["otazka"] == "obnova:kmen:H1-opakovanie:navrat1"]
    assert pc and "návrat 1" in pc[0]["dovod_novy"] and pc[0]["hypoteza"].endswith(":navrat1")


def test_navrat_ide_dalej_aj_druhy_raz(svet):
    d, ops, vol = svet
    _navrat()
    rs = _vycerpaj(ops, 12 + 12 + 1)
    otazky = [r.get("otazka") for r in rs]
    assert "obnova:kmen:H1-opakovanie:navrat2" in otazky          # po prvom návrate všetkých ide druhý
    assert len(set(otazky)) == len(otazky)                        # nič sa neopakuje v tom istom kole návratu


def test_otazka_zavreta_tvorcom_sa_nevracia(svet):
    d, ops, vol = svet
    _navrat()
    H._append(H.ROZ, {"otazka": "obnova:kmen:H2-lr", "stav": "zavreta", "kto": "tvorca", "preco": "test", "kedy": H._now()})
    rs = _vycerpaj(ops, 22)
    assert not any(str(r.get("otazka", "")).startswith("obnova:kmen:H2-lr:navrat") for r in rs)


def test_navrat_vyberie_najblizsiu_hypotezu(svet):
    d, ops, vol = svet
    _navrat()
    _vycerpaj(ops, 12)
    O.zapis_kolo({"udalost": "koniec", "otazka": "obnova:kmen:H4-hodnost", "verdikt": "zlyhanie",
                  "cisla": {"hlavna": [100, 110, 30, 20, 0.08]}})
    st = O.stav()
    h, cls = O.dalsia_uloha(st)
    assert h["id"] == "H4-hodnost" and h["_navrat"] == 1 and cls == ("d1", 1)


def test_technicka_chyba_po_druhom_pade_preskoci_kolo(svet):
    d, ops, vol = svet
    _navrat()

    def pad(*a, **k):
        raise RuntimeError("test: pád tréningu")
    ops["trening"] = pad
    r1, r2, r3 = (O.kolo(ops, *OK, "cpu") for _ in range(3))
    assert [r1["stav"], r2["stav"], r3["stav"]] == ["pad", "pad", "neplatne"]
    assert r3["otazka"] == "obnova:kmen:H1-opakovanie" and O.stav()["stav"] == "bezi"
    assert "obnova:kmen:H1-opakovanie" in H.closed() and "neplatne" in O.DOKONCENE
    r4 = O.kolo(ops, *OK, "cpu")
    assert r4["stav"] == "pad" and "H1-opakovanie" not in str(r4.get("preco"))


def test_bez_predpisu_druhy_pad_zastavi_ako_doteraz(svet):
    d, ops, vol = svet

    def pad(*a, **k):
        raise RuntimeError("test")
    ops["trening"] = pad
    rs = [O.kolo(ops, *OK, "cpu") for _ in range(3)]
    assert rs[-1]["stav"] == "chyba"


def test_chybajuci_subor_zakladu_zastavi(svet):
    d, ops, vol = svet
    _navrat()
    O.uloz({"zaklad": str(d / "neexistuje.pt"), "zaklad_id": "xx", "kolo": 0, "prijate": [], "stav": "bezi"})
    r = O.kolo(ops, *OK, "cpu")
    assert r["stav"] == "chyba" and "chýba" in r["preco"]


def test_poradie_oblasti_logika_programovanie_matematika(svet):
    H.predpis(O.PRIORITA, {"poradie": ["logika", "prog", "mat"]}, "test")
    H._append(H.ROZ, {"otazka": O.OTAZKA_OBLASTI, "stav": "otvorena", "kto": "tvorca", "preco": "test", "kedy": H._now()})
    H.predpis(O.REBRIK, {"n": 10, "min_uspesnost": 0.9, "sady_na_triedu": 2}, "test")
    st = {"zaklad": O.KMEN, "zaklad_id": "kmen", "diag_zaklad": O.KMEN,
          "diag": {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                   "mat1/forma1": {"spravne": 30, "n": 150}, "mat1/forma0": {"spravne": 31, "n": 150},
                   "prog1/forma1": {"spravne": 40, "n": 150}, "prog1/forma0": {"spravne": 42, "n": 150}}}
    assert O.dalsia_uloha(st)[1] == ("d1", 1)                     # logika prvá, hoci matematika je slabšia
    for hid in ("H1-opakovanie", "H2-lr", "H3-kroky", "H4-hodnost", "H5-chyby", "H6-vzor"):
        for cls in (("d1", 1), ("d1", 0)):
            H._append(H.ROZ, {"otazka": O.otazka_triedy(st, hid, cls), "stav": "zavreta", "kto": "test", "preco": "t", "kedy": H._now()})
    assert O.dalsia_uloha(st)[1] == ("prog1", 1)                  # potom programovanie
    assert O.oblast_triedy(("mat2", 0)) == "mat" and O.oblast_triedy(("d2", 1)) == "logika"
