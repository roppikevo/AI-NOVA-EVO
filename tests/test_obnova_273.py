"""Patch 273: jedno kolo na proces - po dokončenom kole nový proces (čistá pamäť karty, aktuálny kód)."""
import pytest

from evo.engine import certifikacia as C
from evo.engine import obnova as O


@pytest.fixture
def stop(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "STOP", tmp_path / "STOP_OBNOVA")
    return tmp_path / "STOP_OBNOVA"


def test_po_dokoncenom_kole_novy_proces(stop):
    volania, ex = [], []
    O.beh_slucky(lambda: volania.append(1) or {"stav": "zlyhanie"}, lambda: ex.append(1))
    assert volania == [1] and ex == [1]                           # len jedno kolo v tomto procese, potom nový


@pytest.mark.parametrize("st", ["caka", "pad", "STOP_OBNOVA", "katalog", "chyba", "stoji"])
def test_bez_dokoncenia_koniec_bez_noveho_procesu(stop, st):
    ex = []
    assert O.beh_slucky(lambda: {"stav": st}, lambda: ex.append(1)) == [{"stav": st}] and ex == []


def test_stop_po_kole_nespusti_novy(stop):
    stop.write_text("")
    ex = []
    O.beh_slucky(lambda: {"stav": "uspech"}, lambda: ex.append(1))
    assert ex == []


def test_sonda_s34():
    r = C.sonda_procesu()["S34_obnova_proces"]
    assert r["presla"], r
    assert "S34_obnova_proces" in C.SONDY
