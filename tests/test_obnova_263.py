"""Patch 263 (Tvorca 12.12 21:58 „Mozes tvoj navrh sa mi paci aplikuj.“): batéria cyklu obnovy ako sudca -
metrika je horšia, len ak je významne horšia (párovo, Holm), nie pri poklese o 5 bodov zo šumu."""
from evo.engine import certifikacia as C
from evo.engine import obnova as O


def test_stare_pravidlo_ostava_citatelne():
    z, k = {"a": {"accuracy": 0.6}}, {"a": {"accuracy": 0.55}}
    assert O.bateria_horsie(z, k, 5) == [("a", -5.0)]
    assert O.bateria_horsie(z, k, {"max_pokles_bodov": 5}) == [("a", -5.0)]
    assert O.bateria_horsie(z, k, {"max_pokles_bodov": 6}) == []


def test_vyznamny_pokles_berie_len_worse_porovnania():
    z = {"a": {"accuracy": 0.6, "correct": "1"}, "b": {"accuracy": 0.5, "correct": "1"}}
    k = {"a": {"accuracy": 0.45, "correct": "0"}, "b": {"accuracy": 0.44, "correct": "0"}}
    porovnaj = lambda a, b, al, sm: {"worse": ["a"]}
    assert O.bateria_horsie(z, k, {"typ": "vyznamny_pokles", "alfa": 0.05}, porovnaj) == [("a", -15.0)]


def test_text_pravidla():
    assert "významne" in O.pravidlo_baterie_text({"typ": "vyznamny_pokles", "alfa": 0.05})
    assert "5 a viac" in O.pravidlo_baterie_text({"max_pokles_bodov": 5})


def test_sonda_vyznamnosti_so_sudcom():
    ok, det = C.sonda_vyznamnosti()
    assert ok, det
    assert "S26_obnova_vyznamnost" in C.SONDY
