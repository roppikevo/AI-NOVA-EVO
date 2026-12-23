"""Patch 235 (the Creator 29.11 18:52): the run of classes decides before the judge by the lamps, with the judge's gate."""
import json
from pathlib import Path

from evo.engine import classes as K
from evo.engine import director as d
from evo.engine import judge as J


def test_the_policy_is_what_the_creator_wrote_and_is_sealed_apart():
    p = K.POLICY_6
    r = p["recipes"][0]
    assert (r["rank"], r["last_blocks"], r["steps"], r["lr"], r["probe_at"], r["neighbour_share"]) == (16, 1, 1000, "5e-5", [200, 500], 0.0)
    assert p["decide_by"] == "lamps" and p["material_avoids_lamp_sets"]
    g = p["lamp_gate"]
    assert tuple(g["forms"]) == J.LAMP_GATE["forms"] and tuple(g["anchors"]) == J.LAMP_GATE["anchors"]
    assert g["max_drop"] == J.LAMP_GATE["max_drop"] and g["p"] == J.LAMP_GATE["p"]
    assert {"d1/forma0", "d1/forma1", "d0/forma1"} <= set(p["prediction"])
    assert K.fingerprint(p) not in {K.fingerprint(x) for x in (K.POLICY, K.POLICY_2, K.POLICY_3, K.POLICY_4, K.POLICY_5)}


def sets(d1_0=108, d1_1=103, d0_0=175, d0_1=168, ded=187):
    def e(k, n, key="correct_hybrid"):
        return {key: "1" * k + "0" * (n - k), "n": n}
    return {"d1/forma0": e(d1_0, 155), "d1/forma1": e(d1_1, 155), "d0/forma0": e(d0_0, 200), "d0/forma1": e(d0_1, 200),
            "deduction": e(ded, 200, "correct")}


def test_the_decision_before_the_judge_is_the_judges_own_number():
    for after in (dict(d1_0=125, d1_1=120), dict(d1_0=125, d1_1=106), dict(d1_0=125, d1_1=120, d0_1=160), {}):
        got = K.lamp_decide(sets(), sets(**after), "d1", K.POLICY_6)
        reasons, _ = J.lamp_gate({"class": "d1", "champion": sets(), "challenger": sets(**after)})
        assert got["judge"] == (not reasons) and got["reasons"] == reasons
    assert K.lamp_decide(sets(), sets(d1_0=125, d1_1=120, d0_1=160), "d1", K.POLICY_6)["fell"]      # an anchor stops it
    assert not K.lamp_decide(sets(), sets(), "d1", K.POLICY_6)["moved"]
    miss = K.lamp_decide(sets(), None, "d1", K.POLICY_6)
    assert not miss["judge"] and miss["fell"]                                                         # missing: thrown away


def test_the_material_never_holds_a_lamp_set():
    rows, _ = K.material_rows("d1", {}, 60, 3, avoid_lamps=True)
    assert len(rows) == 60 and not {json.loads(r)["prompt"] for r in rows} & K.lamp_prompts()


class W:
    def lamps(self, ck):
        return sets(d1_0=125, d1_1=120) if "ch" in ck else sets()

    def probe(self, ck, cls, policy=None):
        return None


def test_the_class_probe_of_this_policy_decides_by_the_lamps_and_only_reports_the_old_probe(monkeypatch):
    st = {"champion": {"name": "v61", "checkpoint": "v61.pt"}, "curriculum": {"run": {"policy": K.POLICY_6}}}
    monkeypatch.setattr(K, "run_of", lambda s: s["curriculum"]["run"])
    monkeypatch.setattr(K, "base_probe", lambda s, w, c: None)
    got = d.class_probe(st, W(), "ch.pt", {"class": "d1"})
    assert got["judge"] and got["moved"] and not got["fell"] and got["old_probe"] is None
    assert got["lamps"]["challenger"]["d1/forma0"]["n"] == 155


def test_the_run_is_never_started_by_the_loop():
    src = Path("evo/engine/director.py").read_text(encoding="utf-8")
    assert src.count("run_start_235(") == 1                          # the definition only - started on the Creator's word
