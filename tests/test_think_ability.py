"""12.11 (the Creator: "povoľujem zmenu sudcu"): conflict after thinking is an ability the judge measures."""
from evo.engine import abilities as A
from evo.engine import director as d
from evo.engine import problems
from evo.learning import skills


def test_think_items_are_fixed_have_sentence_options_and_the_samples_differ():
    a, b = A.think_items(30, "select"), A.think_items(30, "select")
    assert [x["seed"] for x in a] == [x["seed"] for x in b] and len(a) == 30
    assert all(x["seed"] >= skills.EXAM_SEED + A.THINK_STARTS["select"] for x in a)
    assert all(not any(ch.isdigit() for ch in o) for x in a for o in x["options"])
    r = A.think_items(30, "replicate")
    assert not {x["seed"] for x in a} & {x["seed"] for x in r}
    exam = {e["seed"] for e in skills.exam_items("conflict", 400)} | {e["seed"] for e in skills.exam_items("conflict", 200, start=1000)}
    assert not {x["seed"] for x in a + r} & exam


def test_a_sentence_option_names_the_two_observations():
    it = {"prompt": "(1) Lamp F is on. (2) Lamp F is off. Which two cannot both be true?", "lang": "en",
          "options": ["1 and 2"], "answer": 0}
    assert A.sentence_options(it)["options"] == ["Lamp F is on and lamp F is off"]
    assert A.sentence_options({**it, "options": ["1 and 7"]}) is None


def test_the_answer_classes_of_the_think_metric_are_the_places_of_the_right_pair():
    got = A.answer_classes(A.THINK, 20)
    assert got == [str(it["answer"]) for it in A.think_items(20)]


def test_the_think_metric_is_compared_like_any_other():
    n = 500
    before = {A.THINK: {"accuracy": 0.26, "chance": 0.25, "correct": "1" * 130 + "0" * 370}}
    after = {A.THINK: {"accuracy": 0.40, "chance": 0.25, "correct": "1" * 200 + "0" * 300}}
    assert A.compare(before, after, classes=lambda *a: None)["better"] == [A.THINK]
    assert A.compare(after, before, classes=lambda *a: None)["worse"] == [A.THINK]


def test_a_champion_measured_before_the_think_metric_is_measured_once_more(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "BOARD", tmp_path / "abilities.jsonl")
    monkeypatch.setattr(d, "log_event", lambda e: None)
    A.record("c", "c.pt", {"skills/conflict/new": {"accuracy": 0.5, "chance": 0.25, "correct": "10"}})
    calls = []

    class W:
        def abilities(self, ck, name, role="challenger", sample="select"):
            calls.append((name, role))
            return {A.THINK: {"accuracy": 0.2, "chance": 0.25, "correct": "01"}}

    st = {"champion": {"name": "c", "checkpoint": "c.pt"}}
    assert A.THINK in d.ensure_champion_board(st, W()) and calls == [("c", "champion")]


def test_the_conflict_think_recipe_waits_for_its_material_and_the_metric_has_a_name():
    r = d.RECIPES["conflict-think"]
    assert r["trainer"] == "package" and r["steps"] == 12000 and r["needs_material"]
    assert r["material"] == "data/recipes/conflict_think"
    assert "premýšľaní" in problems.describe(A.THINK)


def test_the_champion_is_measured_once_more_only_once(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "BOARD", tmp_path / "abilities.jsonl")
    monkeypatch.setattr(d, "log_event", lambda e: None)
    A.record("c", "c.pt", {"skills/conflict/new": {"accuracy": 0.5, "chance": 0.25, "correct": "10"}})
    calls = []

    class W:
        def abilities(self, ck, name, role="challenger", sample="select"):
            calls.append(name)
            return {"skills/conflict/new": {"accuracy": 0.5, "chance": 0.25, "correct": "10"}}   # no THINK

    st = {"champion": {"name": "c", "checkpoint": "c.pt"}}
    d.ensure_champion_board(st, W())
    d.ensure_champion_board(st, W())
    assert calls == ["c"]


def test_deduction_after_thinking_has_fixed_items_half_in_the_unseen_form():
    a, b = A.deduction_think_items(20), A.deduction_think_items(20)
    assert [x["seed"] for x in a] == [x["seed"] for x in b]
    assert [x["fmt"] for x in a] == [0, 1] * 10
    exam = {e["seed"] for e in skills.exam_items("deduction", 400)} | {e["seed"] for e in skills.exam_items("deduction", 200, start=1000)}
    assert not {x["seed"] for x in a + A.deduction_think_items(20, "replicate")} & exam
    assert A.answer_classes(A.THINK_DED, 20) is not None and A.THINK_DED in A.THINK_METRICS


def test_a_champion_is_measured_once_more_when_a_thinking_metric_is_added(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "BOARD", tmp_path / "abilities.jsonl")
    monkeypatch.setattr(d, "log_event", lambda e: None)
    A.record("c", "c.pt", {A.THINK: {"accuracy": 0.4, "chance": 0.25, "correct": "10"}})
    calls = []

    class W:
        def abilities(self, ck, name, role="challenger", sample="select"):
            calls.append(name)
            return {m: {"accuracy": 0.4, "chance": 0.25, "correct": "10"} for m in A.THINK_METRICS}

    st = {"champion": {"name": "c", "checkpoint": "c.pt"}, "think_remeasured": ["c"]}
    board = d.ensure_champion_board(st, W())
    assert all(m in board for m in A.THINK_METRICS) and calls == ["c"]


def test_the_think_logic_recipe_waits_for_its_material():
    r = d.RECIPES["think-logic"]
    assert r["trainer"] == "package" and r["needs_material"] and r["material"] == "data/recipes/think_logic"
