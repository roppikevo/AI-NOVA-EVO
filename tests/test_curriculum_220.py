"""Patch 220 (the Creator 23.11 "1"): after diag 215 found the short way guilty, the curriculum resumes once with the
full way at every depth; another verdict keeps it paused."""
from evo.engine import director as d


def quiet(monkeypatch):
    ev = []
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: ev.append(rec))
    return ev


def st(verdict):
    s = {"champion": {"name": "c", "checkpoint": "c.pt"}, "attempts": 30, "seed": 1, "history": []}
    d.curriculum_state(s).update({"mix_212": "x", "at_level": 12, "last_attempt": 20, "diag_215": verdict,
                                  "paused": "čaká", "pilot": [1], "pilot_wait": 4, "budget": 3})
    return s


def test_the_curriculum_resumes_once_with_the_full_way_everywhere(monkeypatch):
    ev = quiet(monkeypatch)
    s = st("hlbka0_drzi_vinnik_je_kratky_postup")
    assert d.resume_220(s)
    c = d.curriculum_state(s)
    assert "paused" not in c and c["way_by_depth"] == {0: "full", 1: "full", 2: "full", 3: "full"}
    assert c["pilot_done"] and "pilot" not in c and c["at_level"] == 0 and c["budget"] == d.CURR_MAX
    assert not d.resume_220(s)                           # once
    c["paused"] = "znova"                                # a later pause is not undone by 220
    assert not d.curriculum_due(s)
    assert [e["event"] for e in ev].count("curriculum_resume_220") == 1


def test_another_verdict_keeps_the_curriculum_paused(monkeypatch):
    quiet(monkeypatch)
    s = st("hlbka0_pada_aj_s_plnym_postupom")
    assert not d.curriculum_due(s) and d.curriculum_state(s)["paused"]


def test_the_pilot_no_longer_changes_the_way(monkeypatch):
    quiet(monkeypatch)
    s = st("hlbka0_drzi_vinnik_je_kratky_postup")
    d.resume_220(s)
    r = {"conflict_depth": {"parts": {0: "1" * 50, 1: "1" * 50}, "after": {"parts": {0: "0" * 50, 1: "0" * 50}}}}
    assert d.pilot_check(s, r, 0) is None
    assert set(d.curriculum_state(s)["way_by_depth"].values()) == {"full"}
