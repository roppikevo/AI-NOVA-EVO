"""Patch 264 (Tvorca 12.12 22:10 „potrebujeme server čo najviac využívať. Platí sa za čas, nie výkon.“): kolá
cyklu obnovy za sebou bez prestávky; slučka končí pri prvom kole, ktoré nedobehne do verdiktu."""
from evo.engine import obnova as O


def test_slucka_ide_kym_kola_koncia_verdiktom():
    stavy = iter(["zlyhanie", "uspech", "neplatne", "caka", "zlyhanie"])
    r = O.slucka(lambda: {"stav": next(stavy)})
    assert [x["stav"] for x in r] == ["zlyhanie", "uspech", "neplatne", "caka"]


def test_slucka_konci_pri_stope_a_katalogu():
    for st in ("STOP_OBNOVA", "katalog", "stoji", "pad", "chyba"):
        assert O.slucka(lambda: {"stav": st}) == [{"stav": st}]


def test_slucka_ma_strop():
    assert len(O.slucka(lambda: {"stav": "zlyhanie"}, max_kol=3)) == 3
