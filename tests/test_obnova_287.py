"""Patch 287 (Tvorca 21.12.2026 09:19 voľba „Hĺbka 3 do cyklu“ - „Pridať ju ako triedu s rovnakým sudcom a pravidlami
a odmenu H8 na nej spustiť ako prvú.“). Testy nikdy nepíšu do skutočného evo/director/obnova (patch 271)."""
import tempfile
from pathlib import Path

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O


@pytest.fixture
def svet():
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX)
    with C.docasna_historia(), tempfile.TemporaryDirectory() as d:
        PL.OUTBOX = Path(d) / "outbox"
        H.reopen(H.OTAZKA_170M, "test")
        ops, vol = C.nahradny_svet(Path(d), zisk=0)
        try:
            yield Path(d), ops, vol
        finally:
            O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX = stare


def test_bez_vety_tvorcu_hlbka3_nie_je(svet):
    H.predpis(O.HLBKA3, {"h8_prva": True}, "test")
    assert not O.hlbka3_otvorena()                       # predpis bez otvorenej otázky nestačí
    assert ("d3", 1) not in O.aktivne_triedy()


def test_otazka_bez_predpisu_nestaci(svet):
    H.reopen(O.OTAZKA_HLBKA3, "test")
    assert not O.hlbka3_otvorena()


def test_s_otazkou_a_predpisom_triedy_a_diagnostika(svet):
    H.predpis(O.HLBKA3, {"h8_prva": True}, "test")
    H.reopen(O.OTAZKA_HLBKA3, "test")
    assert O.hlbka3_otvorena()
    assert set(O.TRIEDY_D3) <= set(O.aktivne_triedy())
    st = O.stav()
    st["diag"], st["diag_zaklad"] = {"d1/forma1": {"spravne": 1, "n": 2}, "d1/forma0": {"spravne": 1, "n": 2}}, st["zaklad"]
    assert not O.diag_aktualna(st)
    st["diag"].update({"d3/forma1": {"spravne": 1, "n": 2}, "d3/forma0": {"spravne": 1, "n": 2}})
    assert O.diag_aktualna(st)


def test_zavreta_otazka_hlbku3_vypne(svet):
    H.predpis(O.HLBKA3, {"h8_prva": True}, "test")
    H.reopen(O.OTAZKA_HLBKA3, "test")
    H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA3, "stav": "zavreta", "kto": "tvorca", "preco": "test", "kedy": H._now()})
    assert not O.hlbka3_otvorena()


def test_text_verdiktu_straz_hlbky2():
    t = O.text_verdiktu({"preco": "x"}, [("stráž hĺbky 2 d2/forma1", -20)], 0)
    assert t.startswith("stráž hĺbky 2 d2/forma1: stratila nad limit")


def test_sonda_s47():
    r = C.sonda_hlbky3()["S47_obnova_hlbka3"]
    assert r["presla"], r["detail"]
