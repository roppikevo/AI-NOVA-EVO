"""Patch 278 (Tvorca 16.12 18:16): stráž hĺbky 1 zastaví kolo len pri významnom poklese (znamienkový test strát
proti ziskom, alfa 0,05), nie pri hrubých stratách nad 9."""
import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O
from tests.test_obnova_272 import PRAVIDLO, VAL_OK, VOLNE, CERT_OK, _otvor_d2, _svet, svet  # noqa: F401


def test_test_poklesu(svet):
    assert O.straz_poklesla(7, 11) == (False, None)                   # bez predpisu rozhoduje staré pravidlo
    H.predpis(O.STRAZ, {"typ": "vyznamny_pokles", "alfa": 0.05}, "t")
    assert O.straz_poklesla(7, 11)[0] is False                         # kolo 22: +7/-11, p 0,24
    assert O.straz_poklesla(9, 11)[0] is False                         # kolo 21
    assert O.straz_poklesla(0, 9)[0] is True and O.straz_poklesla(2, 12)[0] is True
    assert O.straz_poklesla(0, 0) == (False, 1.0)


def test_kolo_d2_s_predpisom_vyznamny_pokles_zastavi(svet):
    _otvor_d2(svet)
    H.predpis(O.STRAZ, {"typ": "vyznamny_pokles", "alfa": 0.05}, "t")
    ops, vol = _svet(svet, 0.95, strata_d1=12)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] == "zlyhanie" and len(r["cisla"]["straz_d1"]) == 5 and r["cisla"]["straz_d1"][4] < 0.05


def test_kolo_d2_s_predpisom_maly_pokles_prejde(svet):
    _otvor_d2(svet)
    H.predpis(O.STRAZ, {"typ": "vyznamny_pokles", "alfa": 0.05}, "t")
    ops, vol = _svet(svet, 0.95, strata_d1=3)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] == "uspech" and r["cisla"]["straz_d1"][4] > 0.05


def test_sonda_s39():
    r = C.sonda_straze()["S39_obnova_straz"]
    assert r["presla"], r
    assert "S39_obnova_straz" in C.SONDY
