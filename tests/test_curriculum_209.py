"""Patch 209 (the Creator 21.11, adjusted): the contradiction from the shallow to the deep - the short way, the steps
in the core's thinking, the gate of its own, the levels, the deep-only control, the escape valve, the depth history."""
import json
import time

from evo.engine import abilities as A
from evo.engine import director as d
from evo.engine import hyp_report as HR
from evo.learning import skills, thinking


def item_of(depth, start=3_000_000):
    s = start
    while True:
        it = skills.item("conflict", s, 0)
        s += 1
        if it["feat"]["depth"] == depth and thinking.conflict_path(it):
            return it


# ---- the short way and the steps

def test_the_short_way_states_every_step_and_the_right_pair_and_is_much_shorter():
    for dep in range(4):
        it = item_of(dep)
        short, full = thinking.conflict_way_short(it), thinking.conflict_way(it)
        a, b, path = thinking.conflict_path(it)
        assert all(thinking.logic2.lit(tuple(r[1]), it["lang"]) in short for r in path)
        x, y = sorted((a + 1, b + 1))
        assert short.rstrip(".").endswith(f"{x} a {y}" if it["lang"] == "sk" else f"{x} and {y}")
        nums = it["options"][it["answer"]]
        assert str(x) in nums and str(y) in nums
        if dep >= 2:
            assert len(short) < 0.6 * len(full)


def test_the_steps_of_the_thinking_are_checked_against_the_derivation():
    it = item_of(3)
    w = thinking.conflict_way_short(it)
    c = A.steps_check(it, w)
    assert c == {"required": 3, "found": 3, "bad": 0, "ok": True, "first": True}
    cut = w.split(";")[:2]                                   # cut off after the first step (the 80-token cap)
    assert A.steps_check(it, ";".join(cut))["ok"] is False
    _a, _b, path = thinking.conflict_path(it)
    first = tuple(path[0][1])
    wrong = w + " " + thinking.logic2.lit((first[0], not first[1]), it["lang"])
    assert A.steps_check(it, wrong)["bad"] == 1 and A.steps_check(it, wrong)["ok"] is False


def test_a_direct_contradiction_needs_no_step_and_an_item_without_structure_has_none():
    assert A.steps_check(item_of(0), "")["required"] == 0 and A.steps_check(item_of(0), "")["ok"]
    assert A.steps_check({"prompt": "x"}, "x") is None and A.steps_feat({"prompt": "x"}, "x") == {}


# ---- the items: practice, control, gate

def test_practice_items_have_their_depths_and_never_a_gate_or_judge_item():
    its = thinking.conflict_items(60, seed=3, depths=(2,))
    assert len(its) == 60 and all(i["feat"]["depth"] == 2 for i in its)
    assert not {i["prompt"] for i in its} & A.gate_prompts()


def test_no_level_is_pure_the_other_depths_keep_forty_percent():
    r0 = [json.loads(r) for r in thinking.curriculum_rows(0, 120, 1)]
    assert len(r0) == 120 and {k: sum(r["depth"] == k for r in r0) for k in range(4)} == {0: 72, 1: 16, 2: 16, 3: 16}
    r2 = [json.loads(r) for r in thinking.curriculum_rows(2, 120, 1, deep_share=0.2)]
    assert all(r["topic"] == "conflict-curriculum-short" and "<think>" in r["text"] for r in r2)
    assert {k: sum(r["depth"] == k for r in r2) for k in range(4)} == {2: 48, 0: 16, 1: 16, 3: 40}


def test_the_control_practises_only_the_deep():
    rows = [json.loads(r) for r in thinking.control_rows(40, 2)]
    assert len(rows) == 40 and all(r["topic"] == "conflict-control-short" for r in rows)
    assert {r["depth"] for r in rows} <= {2, 3}


def test_mechanism_b_makes_items_like_the_cores_own_errors():
    like = [{"depth": 1, "observations": 5, "lang": "en"}, {"depth": 1, "observations": 4, "lang": "sk"}]
    its = thinking.conflict_items(10, 4, (1,), like=like)
    assert [(i["feat"]["observations"], i["lang"]) for i in its[:2]] == [(5, "en"), (4, "sk")]


def test_the_gate_is_its_own_and_has_every_depth():
    g = A.gate_items(200)
    judge = {it["prompt"] for smp in A.THINK_STARTS for it in A.think_items(A.THINK_N, smp)}
    assert len(g) == 200 and not {i["prompt"] for i in g} & judge
    assert {i["feat"]["depth"] for i in g} == {0, 1, 2, 3}


# ---- the reports

def entry(rows):
    return {"correct": "".join(c for c, _ in rows), "feat": [f for _, f in rows], "accuracy": 0}


def test_the_gate_report_counts_a_deep_answer_only_with_its_steps_and_gives_the_lower_bound():
    rows = [("1", {"depth": 0})] * 18 + [("0", {"depth": 0})] * 2 \
        + [("1", {"depth": 3, "steps": [3, 3, 0]})] * 5 + [("1", {"depth": 3, "steps": [3, 1, 0]})] * 5
    r = A.gate_report(entry(rows))
    assert r[0]["accuracy"] == 0.9 and r[0]["low"] < 0.8 and r[3]["final"] == 1.0 and r[3]["accuracy"] == 0.5
    assert r[3]["part"] == "1" * 5 + "0" * 5


def test_steps_rates_say_when_the_steps_were_not_recorded():
    old = entry([("1", {"depth": 2}), ("0", {"depth": 3}), ("1", {"depth": 0})])
    assert A.steps_rates(old) == {"uspesnost_finalna": 0.5, "medzikroky_nedostupne": True}
    new = entry([("1", {"depth": 2, "steps": [2, 2, 0]}), ("1", {"depth": 3, "steps": [3, 2, 0]}),
                 ("0", {"depth": 3, "steps": [3, 3, 0]})])
    r = A.steps_rates(new)
    assert {k: r[k] for k in ("uspesnost_finalna", "uspesnost_medzikrokov", "uspesnost_kombinovana")} == \
        {"uspesnost_finalna": 0.6667, "uspesnost_medzikrokov": 0.6667, "uspesnost_kombinovana": 0.3333}


def test_the_depth_report_keeps_the_parts_of_the_challenger_for_the_pair():
    b = {A.THINK: entry([("1", {"depth": 3})] * 4)}
    a = {A.THINK: entry([("0", {"depth": 3})] * 4)}
    assert A.depth_report(b, a)["after"]["parts"][3] == "0000"


# ---- the levels and the escape valve

def gate(acc, n=100):
    """A gate report with these accuracies by depth (the 0/1 strings in order)."""
    out = {}
    for dep, a in enumerate(acc):
        r = round(a * n)
        out[dep] = {"n": n, "right": r, "accuracy": r / n, "low": A.wilson_low(r, n), "final": r / n,
                    "part": "1" * r + "0" * (n - r)}
    return out


def st():
    return {"champion": {"name": "c", "checkpoint": "c.pt"}, "attempts": 0, "seed": 1, "history": []}


def quiet(monkeypatch, tmp_path):
    ev = []
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: ev.append(rec))
    monkeypatch.setattr(d, "save_state", lambda s: None)
    from evo.engine import problems as P
    monkeypatch.setattr(P, "load", lambda path=None: {})
    monkeypatch.setattr(P, "save", lambda reg, path=None: ev.append({"event": "register", "reg": reg}))
    return ev


def test_a_level_is_passed_only_with_its_lower_bound_and_steps_back_when_the_one_before_falls(monkeypatch, tmp_path):
    quiet(monkeypatch, tmp_path)
    s = st()
    assert d.curriculum_level(s, gate([0.72, 0.52, 0.49, 0.45])) == 0
    small = gate([0.9, 0.5, 0.5, 0.5], n=20)                 # 0.90 of 20: the lower bound is under 0.80
    assert d.curriculum_level(s, small) == 0
    assert d.curriculum_level(s, gate([0.92, 0.6, 0.5, 0.4])) == 1
    assert d.curriculum_level(s, gate([0.75, 0.6, 0.5, 0.4])) == 0     # the level before fell under 0.80


def test_the_escape_valve_opens_after_fifteen_attempts_and_changes_the_mechanism(monkeypatch, tmp_path):
    ev = quiet(monkeypatch, tmp_path)
    s = st()
    g = gate([0.72, 0.52, 0.49, 0.45])
    d.curriculum_level(s, g)
    c = d.curriculum_state(s)
    for _ in range(14):
        c["at_level"] += 1
        assert d.escape_valve(s, g) is None
    c["at_level"] += 1
    assert d.escape_valve(s, g) == "mechanism_B" and c["mechanism"] == "B" and c["budget"] == d.CURR_B
    e = next(x for x in ev if x.get("event") == "escape_valve")
    assert e["attempts"] == 15 and e["gate_now"][1] == 0.52
    assert any(x.get("event") == "register" for x in ev)


def test_the_escape_valve_goes_deeper_when_depth_one_rose(monkeypatch, tmp_path):
    quiet(monkeypatch, tmp_path)
    s = st()
    d.curriculum_level(s, gate([0.72, 0.52, 0.49, 0.45]))
    d.curriculum_state(s)["at_level"] = 15
    assert d.escape_valve(s, gate([0.80, 0.70, 0.49, 0.45])) == "deeper" and d.curriculum_state(s)["level"] == 1


def test_after_mechanism_b_the_problem_is_parked_for_this_champion(monkeypatch, tmp_path):
    quiet(monkeypatch, tmp_path)
    s = st()
    g = gate([0.72, 0.52, 0.49, 0.45])
    d.curriculum_level(s, g)
    c = d.curriculum_state(s)
    c.update({"mechanism": "B", "at_level": d.CURR_B, "budget": d.CURR_B})
    assert d.escape_valve(s, g) == "parked" and not d.curriculum_due(s)


def test_seven_days_on_a_level_open_the_escape_valve_too(monkeypatch, tmp_path):
    quiet(monkeypatch, tmp_path)
    s = st()
    g = gate([0.72, 0.52, 0.49, 0.45])
    d.curriculum_level(s, g)
    d.curriculum_state(s).update({"at_level": 3, "since": time.time() - 7.1 * 86400})
    assert d.escape_valve(s, g) == "mechanism_B"


def test_the_curriculum_takes_at_most_every_third_attempt(monkeypatch, tmp_path):
    quiet(monkeypatch, tmp_path)
    s = st()
    assert d.curriculum_due(s)
    d.curriculum_state(s)["last_attempt"] = 10
    s["attempts"] = 12
    assert not d.curriculum_due(s)
    s["attempts"] = 13
    assert d.curriculum_due(s)


# ---- one curriculum attempt and its control

class World:
    def __init__(self):
        self.gated = 0

    def gate(self, checkpoint):
        self.gated += 1
        return {"correct": "1" * 72 + "0" * 28 + "1" * 52 + "0" * 48,
                "feat": [{"depth": 0}] * 100 + [{"depth": 1}] * 100}


def setup_step(monkeypatch, tmp_path):
    ev = quiet(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    from evo.learning import drive
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "material.jsonl").write_text('{"text": "replay"}\n')
    monkeypatch.setattr(drive, "build_material", lambda *a, **k: tmp_path / "r")
    monkeypatch.setattr(thinking, "replay_rows", lambda n=1500, seed=4242: ['{"text": "think replay"}'])
    monkeypatch.setattr(thinking, "curriculum_rows", lambda *a, **k: ['{"text": "level"}'] * 3)
    monkeypatch.setattr(thinking, "control_rows", lambda *a, **k: ['{"text": "deep"}'] * 3)
    runs = []

    def attempt(state, world, name, recipes=None, **k):
        runs.append((name, recipes[name]))
        state["attempts"] += 1
        return {"recipe": name, "conflict_depth": {"after": {"parts": {3: "0101" if "control" in name else "0000"}}}}
    monkeypatch.setattr(d, "attempt", attempt)
    return ev, runs


def test_a_curriculum_attempt_then_its_control_from_the_same_champion(monkeypatch, tmp_path):
    ev, runs = setup_step(monkeypatch, tmp_path)
    s, w = st(), World()
    assert d.curriculum_step(s, w) == "self:curr-conflict-L0-A-1"
    name, rec = runs[0]
    assert rec["steps"] == d.CURR_STEPS and rec["flags"]["--lr"] == d.CURR_LR and rec["self"]["level"] == 0
    e = next(x for x in ev if x.get("event") == "curriculum")
    assert {"uroven", "podiel_ostatnych", "uspesnost_predchadzajucej", "uspesnost_aktualnej", "uspesnost_dalsej"} <= set(e)
    assert d.curriculum_due(s)                                     # the control is pending: next
    assert d.curriculum_step(s, w) == "self:curr-control-L0-1"
    assert runs[1][1]["steps"] == rec["steps"] and runs[1][1]["diagnostic"]
    pair = d.curriculum_state(s)["pairs"][0]
    assert pair["verdict"] == "kurikulum_nevyvratene" and w.gated == 1         # one gate per champion
    assert any(x.get("event") == "curriculum_control" for x in ev)


def test_a_control_after_a_new_champion_is_not_compared(monkeypatch, tmp_path):
    ev, runs = setup_step(monkeypatch, tmp_path)
    s, w = st(), World()
    d.curriculum_step(s, w)
    s["champion"] = {"name": "c2", "checkpoint": "c2.pt"}
    assert d.curriculum_step(s, w) is None and len(runs) == 1
    assert any(x.get("event") == "curriculum_pair_invalid" for x in ev)


def test_a_control_that_beats_the_curriculum_on_the_deep_raises_the_deep_share(monkeypatch, tmp_path):
    quiet(monkeypatch, tmp_path)
    s = st()
    pend = {"name": "self:curr-conflict-L0-A-1", "level": 0, "depth": {"after": {"parts": {3: "0" * 40}}}}
    out = d.curriculum_compare(s, pend, {"recipe": "ctl", "conflict_depth": {"after": {"parts": {3: "1" * 20 + "0" * 20}}}})
    assert out["verdict"] == "kurikulum_neefektivne" and d.curriculum_state(s)["deep_share"] == 0.2
    out = d.curriculum_compare(s, pend, {"recipe": "ctl"})
    assert out["verdict"] == "neoverene"


def test_without_a_gate_the_curriculum_does_nothing(monkeypatch, tmp_path):
    quiet(monkeypatch, tmp_path)
    assert d.curriculum_step(st(), object()) is None


# ---- every champion's depths

def test_every_champion_gets_its_depths_and_a_warning_when_one_fell(monkeypatch, tmp_path):
    quiet(monkeypatch, tmp_path)
    s = st()
    depth = {"by_depth": {0: {"accuracy": 0.72}, 1: {"accuracy": 0.52}, 2: {"accuracy": 0.49}, 3: {"accuracy": 0.45}},
             "after": {"by_depth": {0: {"accuracy": 0.80}, 1: {"accuracy": 0.47}, 2: {"accuracy": 0.49},
                                    3: {"accuracy": 0.46}}, "uspesnost_finalna": 0.5, "medzikroky_nedostupne": True}}
    row = d.depth_history(s, "v62", depth)
    assert row["plytke"] == 0.80 and row["varovanie_hlbka"] == ["hlbka_1"] and row["medzikroky"] == "nedostupne"
    assert s["depth_history"][0]["verzia"] == "v62" and d.depth_history(s, "v63", None) is None


# ---- the report groups the kinds until 20 hypotheses

def test_the_report_groups_the_kinds_until_twenty_and_then_flags_the_unused():
    few = [{"event": "hyp_outcome", "cause_kind": k} for k in ("shallow_material", "missing_step", "forgetting", "x")]
    k = HR.report(few)["kinds"]
    assert k["grouped"] and k["counts"] == {"materiál": 2, "zabúdanie a interferencia": 1, "iné": 1} and "< 20" in k["why"]
    many = [{"event": "hyp_outcome", "cause_kind": "shallow_material"}] * 15 + [{"event": "hyp_outcome", "cause_kind": "mix"}] * 5
    k = HR.report(many)["kinds"]
    assert not k["grouped"] and k["counts"]["mix"] == 5 and "forgetting" in k["unused"]
    assert "Druhy príčin" in HR.text(HR.report(many))
