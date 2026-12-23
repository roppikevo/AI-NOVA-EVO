"""Pripravené meradlá (Tvorca 5.12 20:06): detektor „točí sa“ a potvrdzovacia sada - nič v pečati, nič na jadre."""
from pathlib import Path

from evo.engine import sondy as S


def test_toci_sa_detector():
    assert S.toci_sa("(5) lamp K is on; by the rule if lamp K is on, lamp P is off, so lamp P is off; "
                     "by the rule if lamp P is off, lamp P is off;")["tautologia"]
    r = S.toci_sa("(4) lamp E is on; by the rule if lamp E is on, lamp C is on; by the rule if lamp E is on, lamp C is on")
    assert r["opakovanie"] and r["toci_sa"]
    r = S.toci_sa("(1) lamp A is on; by the rule if lamp A is on, lamp B is on; by the rule if lamp B is on, lamp C is on; "
                  "by the rule if lamp C is on, lamp D is on")
    assert r["bez_uzavretia"] and r["toci_sa"]
    ok = S.toci_sa("(2) lamp G is on; by the rule if lamp G is on, lamp A is off, so lamp A is off; (4) lamp A is on - they contradict.")
    assert not ok["toci_sa"]


def test_the_confirmation_set_is_d1_form1_english_new_seeds_and_never_rewritten(tmp_path, monkeypatch):
    d = S.build(n=5, avoid=set())
    assert d["n"] == 5 and d["form"] == 1 and d["seed0"] == 10_000_000 and len(d["fingerprint"]) == 16
    assert all(it["lang"] == "en" and it.get("fmt") == 1 for it in d["items"])
    monkeypatch.setattr(S, "SADA", tmp_path / "s.json")
    (tmp_path / "s.json").write_text('{"fingerprint": "x", "n": 1}')
    assert S.main(["sada"]) == 0 and (tmp_path / "s.json").read_text() == '{"fingerprint": "x", "n": 1}'


def test_nothing_here_runs_a_core_or_enters_a_seal():
    src = Path("evo/engine/sondy.py").read_text(encoding="utf-8")
    assert "measure_think" not in src and "fingerprint(POLICY" not in src and "blok_run" not in src
