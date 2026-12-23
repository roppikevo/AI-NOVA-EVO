"""13.11 (the Creator: "tak to vykonaj"): less of the card on what cannot pass."""
import time

from evo.engine import abilities as A
from evo.engine import director as d
from evo.engine import judge as J


def _dt(now, h):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(now - h * 3600))


def test_blends_rest_as_one_family_and_drives_rest_like_any_recipe():
    now = time.time()
    st = {"champion": {"name": "L-v9"}, "history": [
        {"recipe": "blend:L-v3~0.3", "champion": "L-v9", "rc": 0, "date": _dt(now, 5)},
        {"recipe": "blend:L-v5~0.15", "champion": "L-v9", "rc": 0, "date": _dt(now, 1)},
        {"recipe": "drive:package:a+b~wide", "champion": "L-v9", "rc": 0, "date": _dt(now, 4)},
        {"recipe": "drive:package:a+b", "champion": "L-v9", "rc": 0, "date": _dt(now, 2)}]}
    assert d.family_resting(st, "blend:L-v7~0.5", now)
    assert d.family_resting(st, "drive:package:a+b~wide", now)
    assert not d.family_resting(st, "drive:intense:a+b", now)
    assert not d.family_resting(st, "self:chain", now)
    assert not d.family_resting(st, "blend:L-v7~0.5", now + (d.FAMILY_REST_H + 1) * 3600)


def test_only_champions_that_can_think_are_blended_in(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "BOARD", tmp_path / "abilities.jsonl")
    A.record("old", "o.pt", {"skills/chain/new": {"accuracy": 0.7, "chance": 0.3, "correct": "1"}})
    A.record("new", "n.pt", {m: {"accuracy": 0.5, "chance": 0.25, "correct": "1"} for m in A.THINK_METRICS})
    assert not d.can_think("old") and d.can_think("new") and d.can_think("never-measured")


def test_the_recipe_that_made_the_champion_does_not_run_again_on_the_same_material(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = tmp_path / "data/recipes/x"
    m.mkdir(parents=True)
    (m / "material.jsonl").write_text("{}\n", encoding="utf-8")
    r = {"needs_material": True, "material": "data/recipes/x"}
    st = {"champion": {"name": "L-v9", "polish": ["x"], "since": time.time() + 10}}
    assert d.made_champion_on_same_material(st, "x", r) and d.made_champion_on_same_material(st, "hyp:x~lr1e-5", r)
    assert not d.made_champion_on_same_material(st, "y", r)
    st["champion"]["since"] = time.time() - 3600                # new material after the champion: worth a try
    assert not d.made_champion_on_same_material(st, "x", r)


RULES = {"abilities": {"text_tolerance_pct": 1.0, "vault_tolerance_pct": 1.0}}


def _v(gain, sets=None, vault=0.0, reasons=(), accept=False):
    return {"accept": accept, "hard_reasons": list(reasons), "reasons": list(reasons) + ([] if accept else ["gain below 0.3 %"]),
            "decision": {"gain_percent": gain, "sets": ["a"]},
            "sets": {"a": {"percent": -gain if sets is None else sets}}, "vault": {"gain_percent": vault}}


def test_hopeless_is_only_a_verdict_no_ability_could_turn():
    assert not J.hopeless(_v(0.4, accept=True), RULES)
    assert not J.hopeless(_v(-0.5), RULES)                       # a new ability may still carry it
    assert J.hopeless(_v(-1.3), RULES)
    assert J.hopeless(_v(-0.2, vault=-1.4), RULES)
    assert J.hopeless(_v(0.1, sets=1.5), RULES)
    assert J.hopeless(_v(0.5, reasons=["code exam fell"]), RULES)
    assert J.hopeless(_v(-0.5), {})                              # no abilities path in the constitution


def test_judge_staged_measures_the_abilities_only_when_they_can_decide(monkeypatch):
    monkeypatch.setattr(J, "held_out_sets", lambda *a: {})
    from evo.engine import constitution
    monkeypatch.setattr(constitution, "verify", lambda sets: RULES)
    monkeypatch.setattr(J, "score", lambda *a, **k: {})
    verdicts = iter([_v(-1.5), _v(-0.4), {"accept": True, "with": "abilities"}])
    monkeypatch.setattr(J, "decide", lambda a, b, rules, ab=None: next(verdicts))
    called = []
    out = J.judge_staged("c", "x", d.Path("."), lambda: called.append(1) or {"better": [], "worse": []})
    assert out["abilities_skipped"] and not called
    out = J.judge_staged("c", "x", d.Path("."), lambda: called.append(1) or {"better": ["m"], "worse": []})
    assert out == {"accept": True, "with": "abilities"} and called == [1]


def test_a_challenger_without_a_text_gain_is_still_measured_on_its_abilities():
    v = _v(0.09)                                  # the text path failed ("gain below 0.3 %"), nothing hard
    assert v["reasons"] and not J.hopeless(v, RULES)
    assert not J.hopeless(_v(-0.87), RULES)       # inside the tolerance of a new ability


def test_an_attempt_refused_by_a_changed_rule_is_no_failure_of_its_family():
    """The Creator 15.11: 1060 (think-chain) was refused only by the old trap rule - with 1063 it is not two failures."""
    now = time.time()
    st = {"champion": {"name": "L-v58"}, "history": [
        {"recipe": "think-chain", "attempt": 1060, "champion": "L-v58", "rc": 0, "date": _dt(now, 16)},
        {"recipe": "hyp:think-chain~lr7.0e-5", "attempt": 1063, "champion": "L-v58", "rc": 0, "date": _dt(now, 14)}]}
    assert 1060 in d.OLD_RULE_ATTEMPTS and not d.family_resting(st, "think-chain", now)
    st["history"][0]["attempt"] = 1059
    assert d.family_resting(st, "think-chain", now)
