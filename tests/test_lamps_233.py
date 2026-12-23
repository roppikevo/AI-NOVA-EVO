"""Patch 233 (the Creator 29.11 17:58): the reading from the lamps beside every probe and judged attempt, deciding nothing."""
from pathlib import Path

from evo.engine import classes as K
from evo.engine import director as d


def _facts_thought(it):
    """A thinking that names the two right observations by their lamps, under wrong numbers."""
    from evo.engine import commit_run as C

    obs = K._OBS_RX.findall(it["prompt"])
    a, b = C.solver_pair(it)
    return f"(9) {obs[a - 1][1]} ; (8) {obs[b - 1][1]} - to si protirečí."


def test_the_lamps_answer_when_the_thinking_names_the_observations_and_are_silent_otherwise():
    items = [it for it in K.pool("d0") if not it["struct"]["rules"]][:10]
    th = [_facts_thought(it) for it in items]
    for it, t in zip(items, th):
        assert K.lamp_read(it, t, False) == (True, True)            # right by the lamps, though the numbers are wrong
        assert K.lamp_read(it, "nič", True) == (True, False)        # silent: the probe's own answer stays
        assert K.lamp_read(it, "nič", False) == (False, False)
    c = K.lamp_columns(items, th[:5] + ["nič"] * 5, "0" * 10)
    assert (c["lampa_odpovedala"], c["lampa_sedi"], c["lampa_mlcala"], c["hybrid"]) == (5, 5, 5, 5)
    assert c["correct_hybrid"] == "1" * 5 + "0" * 5


def test_the_fresh_sets_are_their_own_and_the_unknown_form_is_the_never_practised_one():
    gate = {it["prompt"] for c in ("d0", "d1") for it in K.pool(c)}
    for cls, fmt, n in K.LAMP_SETS:
        items = K.lamp_pool(cls, fmt, n)
        assert len(items) == n and all(K.member(cls, K.feats(it)) for it in items)
        assert all(it["fmt"] == fmt for it in items) and not {it["prompt"] for it in items} & gate
        assert K.lamp_pool(cls, fmt, n) is items                     # the same items every time


class W:
    def __init__(self):
        self.asked = []

    def lamps(self, ck):
        self.asked.append(ck)
        return {"d0/forma0": {"n": 200, "sonda": 131, "lampa_odpovedala": 170, "lampa_sedi": 170, "lampa_mlcala": 30,
                              "hybrid": 175, "correct": "1" * 200}}


def test_beside_a_judged_attempt_the_lamps_are_reported_and_decide_nothing():
    st = {}
    rec = {"verdict": {"accept": False}}
    w = W()
    d.lamps_beside(st, w, {"name": "v61", "checkpoint": "c.pt"}, "x.pt", rec)
    d.lamps_beside(st, w, {"name": "v61", "checkpoint": "c.pt"}, "y.pt", rec)
    assert w.asked == ["c.pt", "x.pt", "y.pt"]                       # the champion's once per champion
    assert rec["lamps"]["decides"] is False and rec["verdict"] == {"accept": False}
    assert rec["lamps"]["challenger"]["d0/forma0"]["hybrid"] == 175 and "correct" not in rec["lamps"]["challenger"]["d0/forma0"]
    d.lamps_beside(st, object(), {"name": "v61", "checkpoint": "c.pt"}, "z.pt", rec)   # a world without lamps: nothing


def test_the_judge_has_the_lamps_only_as_the_gate_of_234():
    assert "def lamp_gate" in Path("evo/engine/judge.py").read_text(encoding="utf-8")   # patch 234, the Creator 18:19
