import pytest

from evo.engine import samooprava as S
from evo.engine import validacia as V


def item(facts, rules, answer_pair):
    return {"prompt": "x", "lang": "en", "options": ["a", "b"], "answer": 0,
            "struct": {"facts": facts, "rules": rules}, "_pair": answer_pair}


D0 = item([("H", False), ("F", True), ("L", False), ("F", False)], [], (2, 4))
D1 = item([("A", True), ("B", True), ("C", False), ("D", True)], [(("A", True), ("C", True))], (1, 3))


def test_chain_depth0_and_1():
    assert V.chain(D0)[:2] in ((2, 4), (4, 2))
    k, j, path = V.chain(D1)
    assert {k, j} == {1, 3} and len(path) == 1


def test_gold_fits_overseer_and_broken_does_not():
    for it in (D0, D1):
        assert S.fits(it, V.gold(it)), V.gold(it)
        assert not S.fits(it, V.broken(it)), V.broken(it)


def test_check_reads_content():
    items = [D0, D1] * 10
    content = lambda its, ths: "".join("1" if S.fits(it, t) else "0" for it, t in zip(its, ths))
    form = lambda its, ths: "".join("1" if "contradict" in t else "0" for t in ths)
    assert V.check(content, items, V.gold, V.broken)["platny"]
    r = V.check(form, items, V.gold, V.broken)
    assert not r["platny"] and not r["paka_ok"]
    dead = lambda its, ths: "0" * len(its)
    assert not V.check(dead, items, V.gold, V.broken)["kanarik_ok"]


def test_usable():
    assert V.usable(D0) and V.usable(D1)
    assert not V.usable(item([("A", True), ("A", False)], [], (1, 2)))
