"""Patch 236 (the Creator 30.11 18:58): the run with many forms in the material, and the loop on text only."""
import json
from pathlib import Path

from evo.engine import classes as K
from evo.engine import director as d


def test_only_the_forms_of_the_material_change_against_235():
    a, b = K.POLICY_6, K.POLICY_7
    ra, rb = a["recipes"][0], b["recipes"][0]
    assert 1 not in rb["forms"] and 0 in rb["forms"] and len(rb["forms"]) == 11
    assert {k: v for k, v in rb.items() if k not in ("id", "forms")} == {k: v for k, v in ra.items() if k != "id"}
    assert b["lamp_gate"] == a["lamp_gate"] and b["decide_by"] == "lamps" and b["material_avoids_lamp_sets"]
    assert K.fingerprint(b) != K.fingerprint(a) and b["version"] == "236-1"


def test_the_material_asks_in_many_forms_and_never_holds_a_lamp_set():
    rows, _ = K.material_rows("d1", {}, 44, 5, avoid_lamps=True, forms=K.POLICY_7["recipes"][0]["forms"])
    prompts = [json.loads(r)["prompt"] for r in rows]
    assert len(rows) == 44 and len({p.split("Vždy")[0].split("Always")[0] for p in prompts}) > 3   # several wrappings
    lamps = K.lamp_prompts()
    assert not set(prompts) & lamps


def test_the_text_only_loop_never_offers_thinking_depth_or_structure(monkeypatch):
    seen = {}
    monkeypatch.setattr(d, "choose", lambda st, recipes=None, **k: seen.setdefault("r", sorted(recipes))[0])
    monkeypatch.setattr(d, "attempt", lambda st, w, name, recipes=None: seen.setdefault("a", name))
    monkeypatch.setattr(d, "save_state", lambda st: None)
    monkeypatch.setattr(d, "log_event", lambda e: None)
    st = {"own_recipes": {"drive:x": {}, "lr-fresh": {"flags": {}}}, "releases": [], "champion": {"name": "v61"}}
    what = d.text_only_step(st, object())
    assert what.startswith("text_only:attempt:")
    assert not [r for r in seen["r"] if d.TEXT_ONLY_NOT.search(r)] and "lr-fresh" in seen["r"]
    for bad in ("think-chain", "conflict-many", "one-more-layer", "drive:x"):
        assert bad not in seen["r"]


def test_the_runs_are_started_only_on_the_creators_word():
    src = Path("evo/engine/director.py").read_text(encoding="utf-8")
    assert src.count("run_start_manual(") == 1 and src.count("run_start_235(") == 1
