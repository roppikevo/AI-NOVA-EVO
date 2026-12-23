"""Patch 238 (the Creator 1.12): the text-only loop never stands - a held line of a new core takes the card."""
from pathlib import Path

from evo.engine import director as d


def setup(monkeypatch, ladder, free=None):
    seen = {"grow": 0, "attempt": []}
    monkeypatch.setattr(d, "load_ladder", lambda: ladder)
    monkeypatch.setattr(d, "grow_step", lambda st, w, **k: seen.__setitem__("grow", seen["grow"] + 1) or {"event": "grow_segment"})
    monkeypatch.setattr(d, "choose", lambda st, recipes=None, **k: free)
    monkeypatch.setattr(d, "attempt", lambda st, w, name, recipes=None: seen["attempt"].append(name))
    monkeypatch.setattr(d, "save_state", lambda st: None)
    monkeypatch.setattr(d, "log_event", lambda e: None)
    return seen


def test_a_line_takes_the_card_and_a_text_recipe_every_fourth_step(monkeypatch):
    seen = setup(monkeypatch, [{"line": "NOVA8-170M", "text_only_line": True}], free="gentle")
    st = {"own_recipes": {}, "releases": [], "champion": {"name": "v61"}, "grown": []}
    out = [d.text_only_step(st, object()) for _ in range(8)]
    assert out.count("text_only:grow:NOVA8-170M") == 6 and seen["attempt"] == ["gentle", "gentle"]


def test_no_text_recipe_free_means_the_line_not_waiting(monkeypatch):
    seen = setup(monkeypatch, [{"line": "NOVA8-170M", "text_only_line": True}], free=None)
    st = {"own_recipes": {}, "releases": [], "champion": {"name": "v61"}, "grown": [], "text_only_n": 3}
    assert d.text_only_step(st, object()) == "text_only:grow:NOVA8-170M" and seen["grow"] == 1


def test_without_a_line_it_is_the_old_text_only_loop(monkeypatch):
    seen = setup(monkeypatch, [{"line": "NOVA8-170M", "text_only_line": True}], free=None)
    st = {"own_recipes": {}, "releases": [], "champion": {"name": "v61"}, "grown": ["NOVA8-170M"]}
    assert d.text_only_step(st, object()) == "waiting_for_hypothesis" and seen["grow"] == 0


def test_a_held_line_is_never_judged_or_released_by_the_loop():
    src = Path("evo/engine/director.py").read_text(encoding="utf-8")
    i = src.index('g.get("hold_judge")')
    assert src.index("grow_judge(", i) > src.index("elif line.get(\"finished\")", i)


def test_an_ordinary_rung_never_takes_the_card(monkeypatch):
    seen = setup(monkeypatch, [{"line": "NOVA8-170M"}], free=None)
    st = {"own_recipes": {}, "releases": [], "champion": {"name": "v61"}, "grown": []}
    assert d.text_only_step(st, object()) == "waiting_for_hypothesis" and seen["grow"] == 0


def test_a_line_without_web_validation_is_selected_on_its_own_validation(monkeypatch, tmp_path):
    """Patch 239 (the Creator 2.12): the English 170M line is not selected on the mixed web validation."""
    monkeypatch.chdir(tmp_path)
    calls = []

    class W:
        web_dir = Path("data/web_v1")

        def run(self, cmd, timeout_h=0):
            calls.append(cmd)
            return 0, ""

    monkeypatch.setattr(d, "save_state", lambda st: None)
    monkeypatch.setattr(d, "log_event", lambda e: None)
    monkeypatch.setattr(d, "side_command", lambda st, w: None)
    for web in (False, None):
        g = {"line": "L", "override": {}, "steps": 10, **({"web_val": web} if web is False else {})}
        d.grow_step({"grow": dict(g, since=0, segments=0), "grown": []}, W())
    assert "--val-extra-dir" not in calls[0] and "--val-extra-dir" in calls[1]
