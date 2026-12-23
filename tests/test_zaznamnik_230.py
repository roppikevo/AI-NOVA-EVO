"""Patch 230 (the Creator 28.11 18:37): the notebook of self-improvement."""
import pytest

from evo.engine import zaznamnik as Z


def test_no_reason_or_expectation_no_entry(tmp_path):
    p = tmp_path / "z.jsonl"
    with pytest.raises(ValueError):
        Z.add("p", "c", "", "e", path=p)
    with pytest.raises(ValueError):
        Z.add("p", "c", "w", " ", path=p)
    assert not p.exists()


def test_the_outcome_is_added_and_never_replaces_the_expectation(tmp_path):
    p = tmp_path / "z.jsonl"
    i = Z.add("hĺbka 1", "mix", "sused sa prepisuje", "hĺbka 0 neklesne", path=p)
    Z.close(i, "hĺbka 0 -4,5", "zhoršilo", ["mix"], path=p, expected="iné")
    (e,) = Z.entries(p)
    assert e["expected"] == "hĺbka 0 neklesne" and e["actual"] == "hĺbka 0 -4,5" and e["verdict"] == "zhoršilo"
    assert len(p.read_text().splitlines()) == 2                   # append-only
    with pytest.raises(ValueError):
        Z.close(i, "x", "neviem", path=p)
    with pytest.raises(ValueError):
        Z.close("z999", "x", "pomohlo", path=p)


def test_a_closed_path_is_read_before_and_refused(tmp_path):
    p = tmp_path / "z.jsonl"
    i = Z.add("hĺbka 1", "A-GEM", "orezať krok", "hĺbka 0 drží", path=p)
    Z.close(i, "hĺbka 0 padla", "zhoršilo", ["A-GEM"], path=p)
    b = Z.before("Hĺbka 1", "  a-gem ", path=p)
    assert b["refuse"] and [e["id"] for e in b["tried"]] == [i]
    with pytest.raises(ValueError):
        Z.add("hĺbka 1", "a-gem", "znova", "tentoraz drží", path=p)
    assert not Z.before("hĺbka 1", "záväzok", path=p)["refuse"]


def test_the_backfill_is_the_documented_steps_once(tmp_path):
    p = tmp_path / "z.jsonl"
    assert Z.backfill(p) == len(Z.BACKFILL) and Z.backfill(p) == 0
    es = {e["id"]: e for e in Z.entries(p)}
    assert es["z007"]["verdict"] == "otvorené" and "actual" not in es["z007"]
    assert all(es[k]["verdict"] in ("zhoršilo", "nepomohlo") for k in ("z001", "z002", "z003", "z004", "z005", "z006"))
    for closed in ("mix", "A-GEM", "hodnosť 32", "d0 na 0,80", "d1 ako kotva", "väčšie jadro ako útek z protirečenia"):
        assert Z.before(Z.D1, closed, path=p)["refuse"], closed
    assert any("prečo:" in line for line in Z.text(p))


def test_an_invalid_test_is_its_own_verdict(tmp_path):
    p = tmp_path / "z.jsonl"
    i = Z.add("záväzok", "229-2", "w", "e", path=p)
    Z.close(i, "v strate chýbalo </think>", "neplatné", path=p)
    assert Z.entries(p)[0]["verdict"] == "neplatné"
