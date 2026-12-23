"""The Creator 18.11: "nemôže tam vznikať výpadok učenia" - when everything rests, the core practises its weakest
ability after thinking on new tasks instead of waiting."""
import json

from evo.engine import abilities as A
from evo.engine import director as d
from evo.learning import drive, thinking


def test_fresh_rows_are_new_each_seed_and_never_the_judges():
    a = thinking.fresh_rows(A.THINK_CHAIN, 1, n=80)
    b = thinking.fresh_rows(A.THINK_CHAIN, 2, n=80)
    assert len(a) == 80 and set(a) != set(b)
    assert not {json.loads(r)["prompt"] for r in a} & thinking.judge_chains()
    assert len(thinking.fresh_rows("skills/deduction/think", 3, n=30)) == 30


def test_when_everything_rests_the_core_practises_its_weakest_thinking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(A, "BOARD", tmp_path / "abilities.jsonl")
    monkeypatch.setattr(d, "LOG", tmp_path / "log.jsonl", raising=False)
    A.record("c", "c.pt", {A.THINK: {"accuracy": 0.5, "correct": "1"}, A.THINK_DED: {"accuracy": 0.98, "correct": "1"},
                           A.THINK_CHAIN: {"accuracy": 0.69, "correct": "1"}})
    rep = tmp_path / "rep"
    rep.mkdir()
    (rep / "material.jsonl").write_text('{"text": "x"}\n', encoding="utf-8")
    monkeypatch.setattr(drive, "build_material", lambda *a, **k: rep)
    monkeypatch.setattr(thinking, "fresh_rows", lambda m, seed, n=6000: [json.dumps({"text": m, "seed": seed})])
    monkeypatch.setattr(thinking, "replay_rows", lambda n=1500, seed=0: [json.dumps({"text": "<think>replay</think>"})])
    monkeypatch.setattr(thinking, "rows", lambda kind, n, seed=0: [json.dumps({"text": f"<think>{kind}</think>"})])
    monkeypatch.setattr(d, "save_state", lambda st: None)
    monkeypatch.setattr(d, "further_blend", lambda st: None)
    monkeypatch.setattr(d, "drive_step", lambda st, w: None)
    calls = []
    monkeypatch.setattr(d, "attempt", lambda st, w, name, recipes=None, **k: calls.append((name, recipes)) or {})
    st = {"champion": {"name": "c"}, "seed": 7}
    what = d.idle_step(st, object(), "everything rests")
    assert what == "self:think-conflict-think-1"
    name, recipes = calls[0]
    assert name == what and recipes[name]["self"]["target"] == A.THINK and recipes[name]["steps"] == 4000
    rows = (tmp_path / "data/drive_v1/self-think/material.jsonl").read_text().splitlines()
    assert len(rows) == 4 and st["fresh_think_n"] == 1 and any("replay" in r for r in rows)
    assert any("<think>deduction</think>" in r for r in rows)          # 23.11: more deduction while practising conflict
    d.idle_step(st, object())
    assert calls[1][0] != calls[0][0] and st["fresh_think_n"] == 2       # a new name, a new seed every time
    assert not d.family_resting({"champion": {"name": "c"}, "history": []}, calls[1][0])


def test_the_boards_are_parsed_once_while_the_file_is_unchanged(tmp_path, monkeypatch):
    f = tmp_path / "abilities.jsonl"
    monkeypatch.setattr(A, "BOARD", f)
    A.record("a", "a.pt", {"m": {"accuracy": 0.5}})
    calls = []
    real = json.loads
    monkeypatch.setattr(A.json, "loads", lambda s, *a, **k: calls.append(1) or real(s, *a, **k))
    first = A.load()
    A.load()
    assert len(first) == 1 and len(calls) == 1               # parsed once
    A.record("b", "b.pt", {"m": {"accuracy": 0.6}})
    assert [r["name"] for r in A.load()] == ["a", "b"]       # an appended board is seen at once
    A.load().append({"x": 1})
    assert len(A.load()) == 2                                # a caller's list does not change the cache


def test_a_target_that_failed_three_times_gives_way_and_then_the_steps_double(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(A, "BOARD", tmp_path / "abilities.jsonl")
    monkeypatch.setattr(d, "LOG", tmp_path / "log.jsonl", raising=False)
    A.record("c", "c.pt", {A.THINK: {"accuracy": 0.5, "correct": "1"}, A.THINK_DED: {"accuracy": 0.98, "correct": "1"},
                           A.THINK_CHAIN: {"accuracy": 0.69, "correct": "1"}})
    rep = tmp_path / "rep"
    rep.mkdir()
    (rep / "material.jsonl").write_text('{"text": "x"}\n', encoding="utf-8")
    monkeypatch.setattr(drive, "build_material", lambda *a, **k: rep)
    monkeypatch.setattr(thinking, "fresh_rows", lambda m, seed, n=6000: [json.dumps({"text": m})])
    monkeypatch.setattr(thinking, "replay_rows", lambda n=1500, seed=0: [])
    monkeypatch.setattr(d, "save_state", lambda st: None)
    st = {"champion": {"name": "c"}, "seed": 7, "history": []}
    got = []

    def fake_attempt(s, w, name, recipes=None, **k):
        got.append((recipes[name]["self"]["target"], recipes[name]["steps"]))
        s["history"].append({"recipe": name, "champion": "c", "rc": 0})
        return {}

    monkeypatch.setattr(d, "attempt", fake_attempt)
    for _ in range(10):
        d.fresh_think_step(st, object())
    targets = [t for t, _ in got]
    assert targets[:3] == [A.THINK] * 3 and targets[3:6] == [A.THINK_CHAIN] * 3 and targets[6:9] == [A.THINK_DED] * 3
    assert [s for _, s in got[:9]] == [4000] * 9 and got[9] == (A.THINK, 8000)     # a new round: twice the steps
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: None)
    while d.fresh_think_step(st, object()) is not None:                            # every round to its end
        pass
    assert len(got) == 9 * len(d.FRESH_ROUNDS) and st["fresh_think_spent"] == "c"   # then it gives way


def test_a_winning_practice_of_the_core_is_no_recipe_to_vary(monkeypatch):
    """20.11: v59 came from self:think-deduction-think-40 - learn_from looked it up among the recipes (KeyError)."""
    monkeypatch.setattr(d, "all_recipes", lambda st: {"gentle": {"flags": {"--lr": "2e-5"}, "steps": 4000}})
    st = {"seed": 1, "attempts": 5, "recipes": {}, "own_recipes": {}}
    assert d.learn_from(st, "self:think-deduction-think-40", True) is None
