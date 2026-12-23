"""Patch 247: the second choice of the closing number - off by default, only where nothing fits."""
import inspect

from evo.engine import samooprava as S

IT = {"prompt": "p", "lang": "en", "struct": {"facts": [["A", 1], ["B", 0]], "rules": [[["A", 1], ["B", 1]]]}}
GOOD = "(1) lamp A is on; by the rule if lamp A is on, lamp B is on, so lamp B is on; (2) lamp B is off - they contradict."
BAD = GOOD.replace("(2) lamp B is off", "(1) lamp B is off")


def test_fixture():
    assert S.fits(IT, GOOD) and not S.fits(IT, BAD)


def test_default_unchanged():
    assert S.solve(IT, lambda it, p: BAD)["stav"] == "nesedel žiadny začiatok"


def test_second_not_called_when_something_fits():
    calls = []
    r = S.solve(IT, lambda it, p: GOOD, second=lambda it, p: calls.append(p) or GOOD)
    assert r["stav"] == "overovač prijal myslenie jadra" and calls == []


def test_second_used_only_when_nothing_fits():
    r = S.solve(IT, lambda it, p: BAD, second=lambda it, p: GOOD)
    assert r["stav"] == "druhá voľba čísla záveru" and r["zaciatok"] is None


def test_second_that_does_not_fit():
    assert S.solve(IT, lambda it, p: BAD, second=lambda it, p: None)["stav"] == "nesedel žiadny začiatok"


def test_night_run_does_not_use_second():
    from evo.engine import noc
    assert "second" not in inspect.getsource(noc.run)


def test_module_imports():
    from evo.engine import druha_volba as D
    assert D.D1_SEED >= 12_000_000 and D.N_ITEMS == 300
