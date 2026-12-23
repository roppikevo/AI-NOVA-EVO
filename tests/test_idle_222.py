"""Patch 222 (the Creator 24.11): the compact way of depth 2-3, no idle card, the transfer by dose of practice."""
import json

from evo.engine import director as d
from evo.learning import skills, thinking


def quiet(monkeypatch):
    ev = []
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: ev.append(rec))
    monkeypatch.setattr(d, "save_state", lambda s: None)
    return ev


def deep_item(depth):
    s = thinking.CURR_SEED
    while True:
        it = skills.item("conflict", s, 0)
        s += 1
        if (it.get("feat") or {}).get("depth") == depth and thinking.conflict_path(it):
            return it


def test_the_compact_way_keeps_the_mark_and_drops_the_rule():
    it = deep_item(3)
    full, comp, short = thinking.conflict_way(it), thinking.conflict_way_compact(it), thinking.conflict_way_short(it)
    assert len(short) < len(comp) < len(full)
    mark = "podľa pravidla teda " if it["lang"] == "sk" else "by the rule so "
    assert comp.count(mark) == len(thinking.conflict_path(it)[2]) == 3
    assert comp.split(";")[0] == full.split(";")[0] and comp.endswith(full[-15:])


def test_the_curriculum_writes_each_depth_its_own_way():
    rows = [json.loads(r) for r in thinking.curriculum_rows(0, 200, 3, {"0": "full", "1": "full", "2": "compact", "3": "compact"})]
    for r in rows:
        compact = ("podľa pravidla teda " in r["text"]) or ("by the rule so " in r["text"])
        assert compact == (r["depth"] >= 2)


def st(**c):
    s = {"champion": {"name": "c", "checkpoint": "c.pt"}, "attempts": 30, "seed": 1, "history": []}
    d.curriculum_state(s).update({"mix_212": "x", "diag_215": "hlbka0_drzi_vinnik_je_kratky_postup", "resume_220": "x",
                                  "last_attempt": 29, **c})
    return s


def test_the_compact_way_comes_once_after_the_resume(monkeypatch):
    ev = quiet(monkeypatch)
    s = st()
    d.curriculum_due(s)
    c = d.curriculum_state(s)
    assert c["way_by_depth"] == {0: "full", 1: "full", 2: "compact", 3: "compact"} and c["compact_222"]
    c["way_by_depth"] = {0: "full"}
    d.curriculum_due(s)
    assert c["way_by_depth"] == {0: "full"}
    assert [e["event"] for e in ev].count("curriculum_compact_222") == 1


def test_an_idle_card_measures_the_dose_then_practises(monkeypatch, tmp_path):
    ev = quiet(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(d, "DOSE_FILE", tmp_path / "dose.json")
    for v in ("NOVA8-88M-v3-v55", "NOVA8-88M-v3-v61"):
        (tmp_path / "evo" / "releases" / v).mkdir(parents=True)
        (tmp_path / "evo" / "releases" / v / "nova_model_fp32.pt").write_text("x")
    seen = []

    class W:
        def transfer(self, ck):
            seen.append(ck)
            return {"transfer/logic-if": {"direct": 0.9, "think": 0.3, "gain": -0.6, "p": 0.0, "useknute": 0.7, "correct_direct": "1"}}
    runs = []
    monkeypatch.setattr(d, "curriculum_step", lambda s, w: runs.append(d.curriculum_due(s)) or "self:curr-x")
    s = st()
    t = [1000.0]
    monkeypatch.setattr(d.time, "time", lambda: t[0])
    assert d.idle_fallback(s, W(), "attempt:x") is None and "idle_since" not in s
    assert d.idle_fallback(s, W(), "waiting_for_hypothesis") is None          # not yet 30 minutes
    t[0] += d.IDLE_AFTER
    assert d.idle_fallback(s, W(), "waiting_for_hypothesis") == "transfer_dose:NOVA8-88M-v3-v55"
    assert d.idle_fallback(s, W(), "all_recipes_resting") == "transfer_dose:NOVA8-88M-v3-v61"
    got = json.loads((tmp_path / "dose.json").read_text())
    assert got["NOVA8-88M-v3-v55"]["transfer/logic-if"] == {"direct": 0.9, "think": 0.3, "gain": -0.6, "p": 0.0, "useknute": 0.7}
    assert d.idle_fallback(s, W(), "waiting_for_hypothesis") == "idle:curriculum:self:curr-x" and runs == [True]
    assert len(seen) == 2
    d.curriculum_state(s)["paused"] = "x"
    assert d.idle_fallback(s, W(), "waiting_for_hypothesis") is None and len(runs) == 1
    assert d.idle_fallback(s, W(), "attempt:y") is None and "idle_since" not in s
