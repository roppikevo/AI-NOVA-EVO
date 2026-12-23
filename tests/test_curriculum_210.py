"""Patch 210 (the Creator 21.11): the short way must not hurt the shallow (a pilot after two attempts), a thinking
budget of 128 tokens as a diagnostic outside the judge, and the depth warning on McNemar instead of a fixed 0.03."""
import json

from evo.engine import director as d
from evo.learning import thinking


def quiet(monkeypatch):
    ev = []
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: ev.append(rec))
    return ev


def st():
    return {"champion": {"name": "c", "checkpoint": "c.pt"}, "attempts": 0, "seed": 1, "history": []}


def rec(d0_before, d0_after, d1_before="1" * 50, d1_after="1" * 50):
    return {"conflict_depth": {"parts": {0: d0_before, 1: d1_before}, "after": {"parts": {0: d0_after, 1: d1_after}}}}


def test_the_way_can_differ_by_depth():
    rows = [json.loads(r) for r in thinking.curriculum_rows(1, 40, 3, {0: "full", 1: "full", 2: "short", 3: "short"})]
    assert all("podľa pravidla" in r["text"] or "by the rule" in r["text"] for r in rows if r["depth"] == 1)
    assert rows[0]["topic"] == "conflict-curriculum-mixed"
    deep = [json.loads(r) for r in thinking.curriculum_rows(2, 20, 3, {0: "full", 1: "full", 2: "short", 3: "short"})]
    assert not any("podľa pravidla" in r["text"] or "by the rule" in r["text"] for r in deep if r["depth"] == 2)


def test_a_short_way_that_hurt_the_shallow_gives_way_to_the_full_one_there(monkeypatch):
    ev = quiet(monkeypatch)
    s = st()
    good, worse = "1" * 80 + "0" * 20, "1" * 66 + "0" * 34
    assert d.pilot_check(s, rec(good, worse), 0) is None                 # one attempt is not enough
    assert d.pilot_check(s, rec(good, worse), 0) == "full_on_shallow"
    c = d.curriculum_state(s)
    assert c["way_by_depth"] == {0: "full", 1: "full", 2: "short", 3: "short"} and c["pilot_done"]
    e = next(x for x in ev if x["event"] == "curriculum_pilot")
    assert e["hurt"] == [0] and e["tests"][0]["p_worse"] < d.PILOT_P
    assert d.pilot_check(s, rec(good, worse), 0) is None                 # decided once


def test_a_short_way_that_did_not_hurt_stays(monkeypatch):
    quiet(monkeypatch)
    s = st()
    a, b = "1" * 80 + "0" * 20, "1" * 79 + "0" * 21
    d.pilot_check(s, rec(a, b), 0)
    assert d.pilot_check(s, rec(a, b), 0) == "short_everywhere" and "way_by_depth" not in d.curriculum_state(s)


def test_the_pilot_looks_only_at_the_shallow_levels_and_needs_measured_depths(monkeypatch):
    quiet(monkeypatch)
    s = st()
    assert d.pilot_check(s, rec("1", "0"), 2) is None and d.pilot_check(s, {}, 0) is None
    assert "pilot" not in d.curriculum_state(s)


class W:
    def __init__(self):
        self.caps = []

    def gate(self, checkpoint, cap=None):
        self.caps.append(cap)
        return {"correct": "1" * 90 + "0" * 10, "feat": [{"depth": 3}] * 100}


def test_the_128_token_diagnostic_runs_once_after_four_curriculum_attempts(monkeypatch):
    ev = quiet(monkeypatch)
    s, w = st(), W()
    c = d.curriculum_state(s)
    c["gates"]["c"] = {3: {"accuracy": 0.45, "final": 0.45}}
    c["n"] = 3
    assert d.cap_diagnostic(s, w) is None and not w.caps
    c["n"] = 4
    out = d.cap_diagnostic(s, w)
    assert w.caps == [128] and out["by_depth"][3] == {"cap80": 0.45, "cap128": 0.9, "final80": 0.45, "final128": 0.9}
    assert d.cap_diagnostic(s, w) is None and w.caps == [128]             # once
    assert any(e["event"] == "curriculum_cap_diagnostic" for e in ev)


def test_the_depth_warning_needs_a_significant_drop_on_the_same_items(monkeypatch):
    quiet(monkeypatch)
    s = st()
    def depth(b1, a1):
        return {"by_depth": {1: {"accuracy": b1.count("1") / len(b1)}}, "parts": {1: b1},
                "after": {"by_depth": {1: {"accuracy": a1.count("1") / len(a1)}}, "parts": {1: a1}}}
    mixed = "0" * 10 + "1" * 50 + "1" * 5 + "0" * 55                    # 10 lost, 5 won: -0.04, noise
    small = d.depth_history(s, "v62", depth("1" * 60 + "0" * 60, mixed))
    assert "varovanie_hlbka" not in small
    big = d.depth_history(s, "v63", depth("1" * 60 + "0" * 60, "1" * 40 + "0" * 80))
    assert big["varovanie_hlbka"] == ["hlbka_1"]


# ---- patch 211: a third state, not enough evidence

def test_a_pilot_on_the_edge_keeps_the_short_way_and_waits_for_more_attempts(monkeypatch):
    ev = quiet(monkeypatch)
    s = st()
    good = "1" * 80 + "0" * 20
    edge = "0" * 4 + "1" * 76 + "1" * 1 + "0" * 19            # 4 lost, 1 won per attempt: pooled p ~ 0.055
    d.pilot_check(s, rec(good, edge), 0)
    assert d.pilot_check(s, rec(good, edge), 0) == "insufficient_evidence"
    c = d.curriculum_state(s)
    assert "way_by_depth" not in c and not c.get("pilot_done")
    assert d.pilot_check(s, rec(good, good), 0) is None             # waits for the 4th
    assert d.pilot_check(s, rec(good, good), 0) == "insufficient_evidence"
    d.pilot_check(s, rec(good, good), 0)
    assert d.pilot_check(s, rec(good, good), 0) == "short_everywhere" and c["pilot_done"]   # at most 6: decided
    assert "way_by_depth" not in c
    assert next(e for e in ev if e["event"] == "curriculum_pilot")["decision"].startswith("nedostatočný dôkaz")


def test_a_clear_harm_is_still_decided_after_two_attempts(monkeypatch):
    quiet(monkeypatch)
    s = st()
    good, bad = "1" * 80 + "0" * 20, "0" * 8 + "1" * 72 + "0" * 20
    d.pilot_check(s, rec(good, bad), 1)
    assert d.pilot_check(s, rec(good, bad), 1) == "full_on_shallow"


# ---- patch 212: the pilot's decision undone once, the counters start again

def test_the_mix_undoes_the_pilots_way_once_and_restarts_the_level(monkeypatch):
    ev = quiet(monkeypatch)
    s = st()
    c = d.curriculum_state(s)
    c.update({"way_by_depth": {0: "full", 1: "full", 2: "short", 3: "short"}, "pilot_done": True, "pilot": [1, 2],
              "at_level": 6})
    assert d.mix_212(s) is True
    assert "way_by_depth" not in c and "pilot_done" not in c and c["at_level"] == 0 and c["budget"] == d.CURR_MAX
    assert d.mix_212(s) is False
    assert next(e for e in ev if e["event"] == "curriculum_mix_212")["undone"]["pilot_done"] is True


# ---- patch 213: the steps in three grades

def test_the_first_step_is_found_or_not():
    from evo.engine import abilities as A
    from evo.learning import skills
    s = 3_000_000
    while True:
        it = skills.item("conflict", s, 0)
        s += 1
        if it["feat"]["depth"] == 3 and thinking.conflict_path(it):
            break
    w = thinking.conflict_way_short(it)
    parts = w.split("; ")
    assert A.steps_check(it, "; ".join(parts[:2]))["first"] is True
    assert A.steps_check(it, parts[0])["first"] is False
    assert A.steps_feat(it, w)["steps"] == [3, 3, 0, 1]


def test_the_steps_are_reported_whole_half_and_first_by_depth():
    from evo.engine import abilities as A
    e = {"correct": "1111", "feat": [{"depth": 3, "steps": [3, 3, 0, 1]}, {"depth": 3, "steps": [3, 2, 0, 1]},
                                     {"depth": 3, "steps": [3, 1, 0, 0]}, {"depth": 2, "steps": [2, 0, 0, 0]}]}
    r = A.steps_rates(e)
    assert r["medzikroky_uspesnost"] == 0.25 and r["medzikroky_ciastocne"] == 0.5 and r["medzikroky_zaciatok"] == 0.5
    assert r["medzikroky_po_hlbkach"][3] == {"finalna": 1.0, "medzikroky_uspesnost": 0.3333, "medzikroky_ciastocne": 0.6667,
                                             "medzikroky_zaciatok": 0.6667}
    old = {"correct": "1", "feat": [{"depth": 3, "steps": [3, 1, 0]}]}
    assert A.steps_detail(old["feat"])["medzikroky_zaciatok"] is None
    g = A.gate_report(e)
    assert g[3]["medzikroky_ciastocne"] == 0.6667


# ---- patch 215: one diagnostic attempt with the full way everywhere, then the curriculum pauses

def test_the_fullway_diagnostic_runs_first_once_and_pauses_the_curriculum(monkeypatch, tmp_path):
    ev = quiet(monkeypatch)
    monkeypatch.setattr(d, "save_state", lambda s: None)
    monkeypatch.chdir(tmp_path)
    from evo.learning import drive
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "material.jsonl").write_text('{"text": "replay"}\n')
    monkeypatch.setattr(drive, "build_material", lambda *a, **k: tmp_path / "r")
    monkeypatch.setattr(thinking, "replay_rows", lambda n=1500, seed=4242: ['{"text": "think replay"}'])
    seen = {}
    monkeypatch.setattr(thinking, "curriculum_rows", lambda level, n, seed, way, *a: seen.update(way=way) or ['{"text": "x"}'])
    runs = []

    def attempt(state, world, name, recipes=None, **k):
        runs.append(name)
        return {"conflict_depth": {"parts": {0: "1" * 80 + "0" * 31}, "after": {"parts": {0: "1" * 78 + "0" * 33}}}}
    monkeypatch.setattr(d, "attempt", attempt)

    class W:
        def gate(self, checkpoint, cap=None):
            raise AssertionError("no gate needed")
    s = st()
    d.curriculum_state(s).update({"last_attempt": 0, "mix_212": "x", "at_level": 4})
    s["attempts"] = 1                                   # not the curriculum's turn - the diagnostic goes anyway
    assert not d.curriculum_due(s)                      # fewer than 5 attempts with the 212 material: not yet
    d.curriculum_state(s)["at_level"] = 10
    assert d.curriculum_step(s, W()).startswith("self:curr-diag-fullway-")
    assert seen["way"] == {0: "full", 1: "full", 2: "full", 3: "full"}
    c = d.curriculum_state(s)
    assert c["diag_215"] == "hlbka0_drzi_vinnik_je_kratky_postup" and c["paused"] and c["at_level"] == 10
    assert not d.curriculum_due(s) and d.curriculum_step(s, W()) is None and len(runs) == 1
    assert [e["phase"] for e in ev if e["event"] == "curriculum_diag_215"] == ["start", "done"]


def test_the_diagnostic_says_when_depth_zero_falls_anyway(monkeypatch, tmp_path):
    quiet(monkeypatch)
    monkeypatch.setattr(d, "save_state", lambda s: None)
    monkeypatch.setattr(d, "curriculum_material", lambda *a, **k: "m")
    monkeypatch.setattr(thinking, "curriculum_rows", lambda *a, **k: [])
    monkeypatch.setattr(d, "attempt", lambda *a, **k: {"conflict_depth": {"parts": {0: "1" * 80 + "0" * 31},
                                                                       "after": {"parts": {0: "1" * 44 + "0" * 67}}}})
    s = st()
    d.curriculum_state(s).update({"mix_212": "x", "at_level": 10})
    d.curriculum_step(s, type("W", (), {"gate": lambda self, c, cap=None: None})())
    c = d.curriculum_state(s)
    assert c["diag_215"] == "hlbka0_pada_aj_s_plnym_postupom" and c["diag_215_tests"][0]["after"] == round(44 / 111, 4)


# ---- 23.11 audit: the way read back from the state file

def test_the_way_by_depth_read_back_from_json_still_counts():
    way = json.loads(json.dumps({0: "full", 1: "full", 2: "short", 3: "short"}))       # keys "0", "1", ...
    rows = [json.loads(r) for r in thinking.curriculum_rows(1, 40, 3, way)]
    assert all("podľa pravidla" in r["text"] or "by the rule" in r["text"] for r in rows if r["depth"] == 1)


# ---- 23.11: more deduction in the curriculum's material (not in the 215 diagnostic)

def test_the_curriculum_material_replays_three_times_more_deduction_but_the_diagnostic_does_not(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    from evo.learning import drive
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "material.jsonl").write_text('{"text": "replay"}\n')
    monkeypatch.setattr(drive, "build_material", lambda *a, **k: tmp_path / "r")
    monkeypatch.setattr(thinking, "replay_rows", lambda n=1500, seed=4242: ['{"text": "think replay"}'])
    asked = []
    monkeypatch.setattr(thinking, "rows", lambda kind, n, seed=0: asked.append((kind, n)) or ['{"text": "ded"}'] * 3)
    out = d.curriculum_material(st(), ['{"text": "conflict"}'], 5)
    assert asked == [("deduction", d.DED_EXTRA)] and d.DED_EXTRA == 1000
    assert sum('"ded"' in l for l in open(f"{out}/material.jsonl")) == 3
    asked.clear()
    d.curriculum_material(st(), ['{"text": "conflict"}'], 5, more_deduction=False)
    assert asked == []
