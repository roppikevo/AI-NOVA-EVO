"""Patch 208 (the Creator 21.11): a checkable refutation, the kind of the cause, the quality of an explanation, the
old buffer thinned once, the conclusion after the judge, the contradiction by depth and what a new champion gave up."""
import json

import pytest

from evo.engine import abilities as A
from evo.engine import director as d
from evo.engine import hyp_report as HR
from evo.learning import teacher_deepseek as T

METRICS = ["skills/conflict/think", "skills/deduction/think", "skills/deduction/chain-think"]
BASES = ["code", "gentle", "think-logic"]


def hyp(**kw):
    h = {"base": "code", "lr": 3e-5, "steps": 5000, "web": 0.9, "code": 0.1,
         "cause": "the material teaches only the direct contradiction, never the chained one",
         "cause_kind": "shallow_material", "change": "deep items", "metric": "skills/conflict/think",
         "refute": {"metric": "skills/conflict/think", "min_gain": 0.05, "guard": "skills/deduction/think", "max_drop": 0.02}}
    h.update(kw)
    return h


def ask_with(h):
    return lambda q, why: json.dumps(h)


# ---- the refutation a machine can check

def test_three_checkable_hypotheses_pass_and_two_vague_ones_are_refused_at_entry():
    ctx = {"metrics": METRICS}
    good = [hyp(), hyp(refute={"metric": "skills/deduction/chain-think", "min_gain": 0.02}),
            hyp(refute={"metric": "skills/deduction/think", "min_gain": 0.1, "guard": "", "max_drop": None})]
    for h in good:
        assert T.hypothesize(ask_with(h), dict(ctx), BASES)["refute"]["metric"] in METRICS
    vague = [hyp(refute="if the contradiction does not get better"),
             hyp(refute={"metric": "reasoning in general", "min_gain": "some"})]
    for h in vague:
        with pytest.raises(ValueError, match="neoveritelna_vyvracajuca_podmienka"):
            T.hypothesize(ask_with(h), dict(ctx), BASES)


def test_an_ability_that_is_not_measured_cannot_refute():
    assert "no measured ability" in T.refute_problem({"metric": "skills/unknown", "min_gain": 0.05}, METRICS)
    assert T.refute_problem({"metric": "skills/conflict/think", "min_gain": 0.05}, METRICS) is None


def test_a_gain_outside_its_range_or_a_guard_without_its_drop_is_refused():
    assert "outside" in T.refute_problem({"metric": METRICS[0], "min_gain": 0.9}, METRICS)
    assert "outside" in T.refute_problem({"metric": METRICS[0], "min_gain": 0}, METRICS)
    assert "max_drop" in T.refute_problem({"metric": METRICS[0], "min_gain": 0.05, "guard": METRICS[1]}, METRICS)


def test_a_cause_without_a_kind_from_the_list_is_refused():
    assert "cause_kind" in T.hypothesis_refusal(hyp(cause_kind="vibes"), [], METRICS)
    assert "cause_kind" in T.hypothesis_refusal(hyp(cause_kind=""), [], METRICS)
    assert T.hypothesis_refusal(hyp(), [], METRICS) is None


def test_a_nested_refutation_is_read_and_chinese_still_refused():
    h = T.parse_hypothesis("Answer: " + json.dumps(hyp()) + " done", BASES)
    assert h["refute"]["guard"] == "skills/deduction/think" and h["cause_kind"] == "shallow_material"
    assert T.parse_hypothesis(json.dumps(hyp(cause="因为")), BASES) is None


def test_the_question_names_the_kinds_of_causes_and_the_measured_abilities():
    q = T.hypothesis_question({"attempts": [], "deficits": [], "metrics": METRICS}, BASES)
    assert all(k in q for k in T.CAUSE_KINDS) and "skills/deduction/chain-think" in q and "min_gain" in q


# ---- the quality of an explanation, from its structure

def test_the_quality_of_an_explanation_is_scored_from_its_structure():
    assert T.quality(hyp(cause="weak"), METRICS) == 0
    assert T.quality(hyp(cause="conflict think low"), METRICS) == 0          # a tautology: only the ability named
    assert T.quality(hyp(cause_kind="other"), METRICS) == 1
    assert T.quality(hyp(refute="if it fails"), METRICS) == 2
    assert T.quality(hyp(), METRICS) == 3


def test_every_answer_leaves_its_score_also_when_refused():
    ctx = {"metrics": METRICS}
    with pytest.raises(ValueError):
        T.hypothesize(ask_with(hyp(cause_kind="none")), ctx, BASES)
    assert [s["quality"] for s in ctx["_scores"]] == [1, 1] and all(s["refused"] for s in ctx["_scores"])


# ---- the kind of the cause changed, or only the settings

def test_the_mechanism_changed_is_a_changed_kind_of_cause_with_the_settings_as_ratios():
    avoid = [{"base": "code", "lr": 1e-5, "steps": 2500, "web": 0.8, "code": 0.1, "cause_kind": "shallow_material"}]
    same = d.mechanism_change(hyp(), avoid)
    assert same["changed"] is False and same["lr_x"] == 3.0 and same["steps_x"] == 2.0 and same["web_d"] == 0.1
    assert d.mechanism_change(hyp(cause_kind="forgetting"), avoid)["changed"] is True
    assert d.mechanism_change(hyp(base="gentle"), avoid) == {"changed": None}      # the first of its family


# ---- the old buffer thinned once

def _old(i, fam):
    return {"name": f"hyp:{fam}~{i}", "recipe": {"parent": fam, "steps": 3000 + 1000 * i,
            "flags": {"--lr": f"{1e-5 * (i + 1):.1e}", "--bulk-frac": "0.9", "--code-frac": "0.05"}}}


def test_the_old_hypotheses_are_thinned_to_five_varied_ones_and_not_counted_as_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: None)
    fams = ["think-logic"] * 13 + ["conflict-think"] * 3 + ["think-chain"] * 2 + ["conflict-many"] * 2
    new = {"name": "hyp:new", "recipe": {"parent": "think-chain", "refute": {"metric": "m", "min_gain": 0.05}}}
    b = {"queue": [_old(i, f) for i, f in enumerate(fams)] + [new]}
    gone = d.hyp_prune_old(b)
    old_left = [e for e in b["queue"] if e is not new]
    assert len(old_left) == 5 and len({e["recipe"]["parent"] for e in old_left}) >= 3 and new in b["queue"]
    assert len(gone) == 15 and all(e["status"] == "vyradena_pred_208" for e in gone) and b["pruned_208"]


def test_the_thinning_happens_once(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "HYP_BUFFER_PATH", tmp_path / "hypotheses.json")
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: None)
    monkeypatch.setattr(d, "all_recipes", lambda st: {f: {"flags": {}} for f in ("think-logic", "conflict-think")})
    monkeypatch.setattr(d, "tried_on", lambda st: {})
    monkeypatch.setattr(d, "hypothesis_bases", lambda st: [])
    d.hyp_buffer_save({"queue": [_old(i, "think-logic") for i in range(8)]})

    class W:
        def teacher_hypothesis(self, context, bases, only=None):
            raise AssertionError("no bases: not asked")
    st = {"champion": {"name": "c"}}
    d.hyp_top_up(st, W())
    b = d.hyp_buffer_load()
    assert len(b["queue"]) == 5 and len(b["retired"]) == 3
    b["queue"] += [_old(20 + i, "think-logic") for i in range(4)]
    d.hyp_buffer_save(b)
    d.hyp_top_up(st, W())
    assert len(d.hyp_buffer_load()["queue"]) == 9          # not thinned again


# ---- the conclusion after the judge

def rec(after, released=False, before=0.538):
    return {"released": "v62" if released else None,
            "ability_metrics": {"skills/conflict/think": [before, after], "skills/deduction/think": [0.956, 0.92]}}


def test_a_refused_attempt_whose_refutation_happened_refutes_the_explanation():
    out = d.hyp_conclusion(hyp(), rec(0.55))
    assert out["nastala_vyvracajuca"] is True and out["zaver"] == "vysvetlenie_nespravne"
    assert out["guard_broken"] is True and out["guard_drop"] == pytest.approx(0.036, abs=1e-4)


def test_a_refused_attempt_whose_refutation_did_not_happen_fell_short_in_training():
    out = d.hyp_conclusion(hyp(), rec(0.62))
    assert out["nastala_vyvracajuca"] is False and out["zaver"] == "realizacia_nedostatocna"


def test_an_accepted_attempt_confirms_or_passes_with_a_refuted_explanation():
    assert d.hyp_conclusion(hyp(), rec(0.62, True))["zaver"] == "potvrdene"
    assert d.hyp_conclusion(hyp(), rec(0.54, True))["zaver"] == "prijate_vysvetlenie_neplatne"


def test_without_measured_abilities_or_a_refutation_nothing_is_concluded():
    assert d.hyp_conclusion(hyp(), {"released": None})["zaver"] == "neoverene"
    assert d.hyp_conclusion({"cause": "old"}, rec(0.6))["zaver"] == "bez_podmienky"


def test_the_board_metrics_are_kept_for_the_refutation():
    r = {}
    d.keep_ability_metrics(r, {"metrics": {"skills/x": {"before": 0.5, "after": 0.6}}, "depth": {"stage": "shallow"}})
    assert r["ability_metrics"] == {"skills/x": [0.5, 0.6]} and r["conflict_depth"]["stage"] == "shallow"


# ---- the contradiction by depth (reported, not judged)

def board(by_depth):
    correct, feat = "", []
    for depth, (right, n) in by_depth.items():
        correct += "1" * right + "0" * (n - right)
        feat += [{"depth": depth}] * n
    return {A.THINK: {"accuracy": correct.count("1") / len(correct), "correct": correct, "feat": feat}}


def test_the_contradiction_is_split_into_shallow_and_deep_on_v61s_numbers():
    v61 = board({0: (80, 111), 1: (71, 137), 2: (61, 124), 3: (57, 128)})
    r = A.depth_report(v61)
    assert r["contradiction_shallow"] == round(80 / 111, 4) and r["contradiction_deep"] == round(57 / 128, 4)
    assert r["by_depth"][1] == {"right": 71, "n": 137, "accuracy": round(71 / 137, 4)} and r["stage"] == "shallow"


def test_the_deep_practice_comes_after_the_shallow_gate_and_transfer_is_judged_by_mcnemar():
    before = board({0: (80, 111), 3: (57, 128)})
    stalls = board({0: (100, 111), 3: (60, 128)})
    r = A.depth_report(before, stalls)
    assert r["stage"] == "deep" and r["transfer"].startswith("stalls")      # +0.023 deep: noise, not transfer
    works = board({0: (100, 111), 3: (85, 128)})
    assert A.depth_report(before, works)["transfer"] == "works"
    assert A.depth_report(before, board({0: (90, 111), 3: (90, 128)}))["stage"] == "shallow"
    assert A.depth_report({}) is None


# ---- what a new champion gave up

def test_a_new_champion_shows_what_it_gained_kept_and_gave_up():
    cmp = {"better": ["skills/conflict/think"], "metrics": {
        "skills/conflict/think": {"before": 0.538, "after": 0.6, "only_a": 2, "only_b": 30, "p": 0.0001},
        "skills/deduction/think": {"before": 0.956, "after": 0.94, "only_a": 6, "only_b": 2, "p": 0.29},
        "skills/deduction/chain-think": {"before": 0.988, "after": 0.985, "only_a": 2, "only_b": 1, "p": 1.0},
        "skills/x": {"before": 0.5, "after": 0.51, "only_a": 3, "only_b": 5, "p": 0.7}}}
    out = A.champion_diff(cmp)
    assert out["zlepsene"] == {"skills/conflict/think": 0.062} and "skills/deduction/think" in out["obetovane"]
    assert set(out["nezmenene"]) == {"skills/deduction/chain-think", "skills/x"}
    assert out["varovanie_strop"] == ["skills/deduction/chain-think"]


# ---- the report

def test_the_report_compares_changed_and_unchanged_mechanisms_and_proposes_a_stricter_rule():
    evs = [{"event": "hyp_outcome", "mechanism": {"changed": True}, "gain_percent": 0.2, "accepted": False,
            "author": "teacher-Groq", "zaver": "vysvetlenie_nespravne"},
           {"event": "hyp_outcome", "mechanism": {"changed": False}, "gain_percent": 0.1, "accepted": False,
            "author": "teacher-Groq", "zaver": "realizacia_nedostatocna"},
           {"event": "hyp_buffered", "mechanism": {"changed": True}, "quality": 3},
           {"event": "hyp_quality", "quality": 1, "refused": "x"}, {"event": "hyp_quality", "quality": 0, "refused": "y"}]
    r = HR.report(evs)
    assert r["by_mechanism"]["changed"]["mean_gain"] == 0.2 and r["by_mechanism"]["unchanged"]["mean_gain"] == 0.1
    assert r["nove_a_kvalitne"] == 1 and r["nove_a_vagne"] == 2 and r["propose_stricter_rule"]
    assert r["teachers"]["teacher-Groq"] == {"vysvetlenie_nespravne": 1, "realizacia_nedostatocna": 1}
    assert "NÁVRH" in HR.text(r)


def test_the_report_reads_the_log(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text(json.dumps({"event": "hyp_outcome", "gain_percent": 0.1}) + "\nnot json\n" + json.dumps({"event": "attempt"}) + "\n")
    assert HR.report(HR.events(p))["outcomes"] == 1
