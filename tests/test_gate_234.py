"""Patch 234 (the Creator 29.11 17:58, 18:19): the reading from the lamps as one more hard gate of the judge."""
import numpy as np

from evo.engine import judge as J


def sets(d1_0=108, d1_1=103, d0_0=175, d0_1=168, ded=187):
    def e(k, n, key="correct_hybrid"):
        return {key: "1" * k + "0" * (n - k), "n": n}
    return {"d1/forma0": e(d1_0, 155), "d1/forma1": e(d1_1, 155), "d0/forma0": e(d0_0, 200), "d0/forma1": e(d0_1, 200),
            "deduction": e(ded, 200, "correct")}


def gate(**after):
    return J.lamp_gate({"class": "d1", "champion": sets(), "challenger": sets(**after)})


def test_a_paired_rise_in_both_forms_with_the_anchors_held_passes():
    r, rep = gate(d1_0=125, d1_1=120, d0_0=170, d0_1=163, ded=182)    # anchors exactly -2.5 points
    assert r == [] and rep["rise"]["d1/forma0"]["after"] == 125 and set(rep["anchors"]) == {"d0/forma0", "d0/forma1", "deduction"}


def test_no_softer_way():
    assert any("d1/forma1 bez párového" in x for x in gate(d1_0=125, d1_1=106)[0])        # r16: the unknown form did not rise
    assert any("kotva d0/forma1" in x for x in gate(d1_0=125, d1_1=120, d0_1=160)[0])     # r16: depth 0, unknown form -4
    assert any("kotva deduction" in x for x in gate(d1_0=125, d1_1=120, ded=180)[0])
    assert gate()[0]                                                                       # nothing moved
    assert J.lamp_gate({"class": "d1", "error": "x"})[0] and J.lamp_gate({"class": "d1", "champion": sets()})[0]
    assert J.lamp_gate({"class": "d2", "champion": sets(), "challenger": sets()})[0]      # no lamp sets for the class


def _scores(loss):
    rng = np.random.default_rng(0)
    seq = {n: rng.random(400) * 0 + loss for n in ("dataset", "web_sk")}
    return {"seq": seq, "code": list(range(50)), "creator": 1.0, "params": 1}


def test_the_gate_is_hard_in_decide_and_without_lamps_nothing_changes():
    import pytest

    pytest.importorskip("evo.collective.stats")
    rules = {**J.DEFAULT_RULES, "decision_sets": ["dataset", "web_sk"], "vault_sets": []}
    a, b = _scores(3.0), _scores(2.9)
    plain = J.decide(a, b, rules)
    lam = {"class": "d1", "champion": sets(), "challenger": sets()}
    gated = J.decide(a, b, rules, lamps=lam)
    assert not gated["accept"] and any(x.startswith("lampy:") for x in gated["reasons"]) and "lamps" in gated
    assert gated["hard_reasons"] and all(x.startswith("lampy:") for x in gated["hard_reasons"])
    assert "lamps" not in plain and [x for x in plain["reasons"] if x.startswith("lampy")] == []
    ok = J.decide(a, b, rules, lamps={"class": "d1", "champion": sets(), "challenger": sets(d1_0=125, d1_1=120)})
    assert not [x for x in ok["reasons"] if x.startswith("lampy")]
