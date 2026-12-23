"""Patch 223 (the Creator 25.11): the way of the curriculum's rows follows the level being practised."""
import json

from evo.engine import director as d


def test_the_way_follows_the_level_once(monkeypatch):
    ev = []
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: ev.append(rec))
    s = {"champion": {"name": "c", "checkpoint": "c.pt"}, "attempts": 30, "seed": 1, "history": []}
    c = d.curriculum_state(s)
    c.update({"mix_212": "x", "diag_215": "hlbka0_drzi_vinnik_je_kratky_postup", "resume_220": "x", "last_attempt": 29})
    d.curriculum_due(s)
    assert c["compact_222"] and c["way_223"]
    assert d.level_way(c, 0) == d.FULL_WAY and d.level_way(c, 1) == d.FULL_WAY
    assert d.level_way(c, 3) == {0: "full", 1: "full", 2: "compact", 3: "compact"}
    back = json.loads(json.dumps(c))                 # the state file: the keys come back as text
    assert d.level_way(back, 2) == {"0": "full", "1": "full", "2": "compact", "3": "compact"}
    assert not d.way_by_level_223(s)
    assert [e["event"] for e in ev].count("curriculum_way_223") == 1


def test_without_the_level_ways_the_one_way_holds():
    assert d.level_way({"way_by_depth": {0: "short"}}, 2) == {0: "short"} and d.level_way({}, 0) == "short"
