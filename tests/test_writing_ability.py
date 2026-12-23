"""7.11 (the Creator: "súhlasím so zmenou sudcu"): writing its own tasks is an ability the judge measures."""
import json

import pytest

from evo.engine import abilities as A
from evo.engine import director as d
from evo.learning import selfwrite

GOOD = "If lamp Q is on, lamp R is on. Lamp Q is on. Is lamp R on?"


def _row(acc, n=500):
    k = int(acc * n)
    return {"accuracy": round(k / n, 4), "chance": 0.0, "correct": "1" * k + "0" * (n - k)}


def _moved(base, gained, n=500):
    k = int(base * n)
    return {"accuracy": round((k + gained) / n, 4), "chance": 0.0, "correct": "1" * (k + gained) + "0" * (n - k - gained)}


def test_writing_items_are_fixed_by_their_seed_and_the_samples_differ():
    a, b = A.writing_tasks(20, "select"), A.writing_tasks(20, "select")
    assert [x["seed"] for x in a] == [x["seed"] for x in b]
    assert [[e["seed"] for e in x["examples"]] for x in a] == [[e["seed"] for e in x["examples"]] for x in b]
    r = A.writing_tasks(20, "replicate")
    assert not {x["seed"] for x in a} & {x["seed"] for x in r}


def test_a_good_task_must_pass_the_checker_be_its_own_and_not_practised(monkeypatch, tmp_path):
    import nova.generate
    import nova.tokenizer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nova.generate, "load_checkpoint_model", lambda p: (__import__("torch").nn.Linear(1, 1), None))
    monkeypatch.setattr(nova.tokenizer.NovaTokenizer, "load", staticmethod(lambda p: None))
    outs = iter([GOOD, "blah blah", GOOD.replace("Q", "S").replace("R", "T"), GOOD] * 3)
    monkeypatch.setattr(selfwrite, "write_one", lambda *a, **k: next(outs))
    r = A.measure_writing("x.pt", "t.json", n=4, device="cpu")
    assert r["correct"] == "1011" and r["accuracy"] == 0.75 and r["chance"] == 0.0 and len(r["feat"]) == 4
    # a task it has practised on is written from memory: not counted
    m = tmp_path / "data/self_v3/NOVA-x-1/corrections"
    m.mkdir(parents=True)
    (m / "material.jsonl").write_text(json.dumps({"prompt": GOOD, "topic": "chain"}) + "\n", encoding="utf-8")
    r = A.measure_writing("x.pt", "t.json", n=4, device="cpu")
    assert r["correct"] == "0010"


def test_a_task_with_no_thinking_in_it_is_not_a_good_task(monkeypatch, tmp_path):
    import nova.generate
    import nova.tokenizer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nova.generate, "load_checkpoint_model", lambda p: (__import__("torch").nn.Linear(1, 1), None))
    monkeypatch.setattr(nova.tokenizer.NovaTokenizer, "load", staticmethod(lambda p: None))
    outs = iter(["If lamp K is off, lamp G is on. Lamp M is on. Is lamp G on?",          # the fact is about no rule
                 "If lamp C is off, lamp C is off. If lamp J is on, lamp G is on. Lamp J is on. Is lamp G on?",
                 "If lamp K is on, lamp G is on. Lamp K is off. Is lamp G on?"])           # cannot tell, but thought
    monkeypatch.setattr(selfwrite, "write_one", lambda *a, **k: next(outs))
    r = A.measure_writing("x.pt", "t.json", n=3, device="cpu")
    assert r["correct"] == "001" and [f["trivial"] for f in r["feat"]] == [True, True, False]


def test_more_writing_above_the_cap_does_not_count_but_worse_writing_always_does():
    up = A.compare({A.WRITING: _row(0.20)}, {A.WRITING: _moved(0.20, 60)})
    assert up["better"] == [A.WRITING]
    capped = A.compare({A.WRITING: _row(0.50)}, {A.WRITING: _moved(0.50, 60)})
    assert capped["better"] == [] and A.WRITING in capped["capped"]
    down = A.compare({A.WRITING: _row(0.60)}, {A.WRITING: _moved(0.60, -60)})
    assert down["worse"] == [A.WRITING]


def test_writing_is_one_metric_among_the_others_with_its_own_target():
    other = {"skills/chain/new": {"accuracy": 0.95, "chance": 0.33, "correct": "1" * 190 + "0" * 10}}
    for acc, kind in ((0.15, "weak"), (0.30, "frontier"), (0.60, None)):
        rows = [{"name": "c", "role": "champion", "board": {**other, A.WRITING: _row(acc)}}]
        got = [g for g in A.deficits(rows, "c") if g["metric"] == A.WRITING]
        assert (got[0]["kind"] if got else None) == kind
    rows = [{"name": "c", "role": "champion", "board": {**other, A.WRITING: _row(0.15)}}]
    assert next(g for g in A.deficits(rows, "c") if g["metric"] == A.WRITING)["gap"] == pytest.approx(0.10)


def test_writing_is_withdrawn_after_fifty_judged_attempts_without_getting_better(monkeypatch):
    monkeypatch.setattr(d, "log_event", lambda e: None)
    st = {"champion": {"name": "c"}}
    plain = {"metrics": {A.WRITING: {}}, "better": [], "worse": []}
    for _ in range(d.WRITE_EXIT - 1):
        d.writing_exit(st, plain)
    assert not st["writing"]["withdrawn"]
    d.writing_exit(st, plain)
    assert st["writing"]["withdrawn"]
    out = d.writing_exit(st, {"metrics": {A.WRITING: {}}, "better": [A.WRITING], "worse": [A.WRITING, "x"]})
    assert out["better"] == [] and out["worse"] == ["x"]


def test_once_writing_got_better_it_is_not_withdrawn(monkeypatch):
    monkeypatch.setattr(d, "log_event", lambda e: None)
    st = {"champion": {"name": "c"}}
    d.writing_exit(st, {"metrics": {A.WRITING: {}}, "better": [A.WRITING], "worse": []})
    for _ in range(d.WRITE_EXIT + 5):
        d.writing_exit(st, {"metrics": {A.WRITING: {}}, "better": [], "worse": []})
    assert st["writing"]["improved"] and not st["writing"]["withdrawn"]


def test_a_champion_whose_own_practice_was_judged_without_writing_gets_one_more(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "BOARD", tmp_path / "abilities.jsonl")
    st = {"self_tried": {"c": {"date": "x"}}}
    assert not d.self_due(st, "c")                    # not measured on writing yet: nothing to gain
    A.record("c", "c.pt", {A.WRITING: _row(0.15)})
    assert d.self_due(st, "c")
    st["self_tried"]["c"]["v"] = d.SELF_V
    assert not d.self_due(st, "c")
    assert d.self_due(st, "new")


# ---- 7.11 patch 175: H-W1, the chain floor, the stage 0.10

from evo.learning import logic2


def test_the_repair_gives_a_task_without_thinking_a_fact_of_its_rules():
    c = logic2.repair("If lamp K is off, lamp G is on. Lamp M is on. Is lamp G on?")
    assert c is not None and logic2.trivial(c) is None and "Lamp K is off." in c["prompt"] and c["answer"] == "yes"
    assert any("no rule names" in w for w in c["wrong"])
    c = logic2.repair("If lamp C is off, lamp C is off. If lamp J is on, lamp G is on. Lamp J is on. Is lamp G on?")
    assert c is not None and "lamp C" not in c["prompt"] and any("one lamp" in w for w in c["wrong"])


def test_its_own_practice_keeps_no_task_without_thinking_and_repairs_it(monkeypatch):
    outs = iter(["If lamp K is off, lamp G is on. Lamp M is on. Is lamp G on?",
                 "If lamp K is on, lamp G is on. Lamp K is on. Is lamp G on?"] * 50)
    monkeypatch.setattr(selfwrite, "write_one", lambda *a, **k: next(outs))
    wrong = selfwrite.diagnostic_items()[:6]
    r = selfwrite.write(None, None, wrong, n=5, max_tries=4, balance=False)
    assert [c["prompt"] for c in r["kept"]] == ["If lamp K is on, lamp G is on. Lamp K is on. Is lamp G on?"]
    assert sum(1 for x in r["log"] if x.get("trivial")) == 2
    rows = selfwrite.corrections(r["log"], r["kept"])
    assert rows and all(logic2.check(x["text"].split(": ", 1)[1]) for x in rows if x["topic"] == "chain-writing")


def test_the_chain_floor_is_a_test_not_one_noisy_number():
    row = lambda acc, n=200: {"correct": "1" * int(acc * n) + "0" * (n - int(acc * n))}
    assert not d.below_floor(row(0.725))          # v54 itself on one sample
    assert d.below_floor(row(0.66))
    assert not d.below_floor(None)


def test_the_practice_stops_on_the_creators_conditions():
    rows = {"skills/chain/new": {"accuracy": 0.6, "correct": "1" * 120 + "0" * 80}}
    assert d.self_stop_reasons({}, rows)
    assert d.self_stop_reasons({"abilities": {"worse": ["skills/chain/form"]}}, {})
    assert d.self_stop_reasons({"abilities": {"worse": [A.WRITING]}}, {})
    assert not d.self_stop_reasons({"verdict": {"decision": {"lo": 0.01, "gain_percent": -0.4}}}, {})   # text: text_pause
    assert not d.self_stop_reasons({"abilities": {"worse": ["skills/ordering/new"]}, "verdict": {"decision": {"lo": -0.01}}}, {})
    st = {"self_paused": {"why": ["x"]}}
    assert not d.self_due(st, "anyone")


def test_writing_has_a_first_stage_of_ten_percent():
    other = {"skills/chain/new": {"accuracy": 0.95, "chance": 0.33, "correct": "1" * 190 + "0" * 10}}
    rows = [{"name": "c", "role": "champion", "board": {**other, A.WRITING: _row(0.03)}}]
    g = next(g for g in A.deficits(rows, "c") if g["metric"] == A.WRITING)
    assert g["stage"] == 0.10 and g["gap"] == pytest.approx(0.07)
    rows = [{"name": "c", "role": "champion", "board": {**other, A.WRITING: _row(0.15)}}]
    assert next(g for g in A.deficits(rows, "c") if g["metric"] == A.WRITING)["stage"] == 0.25


def test_the_teacher_is_not_offered_a_resting_family(monkeypatch):
    st = {"champion": {"name": "NOVA8-88M-v3-v54"}, "history": []}
    monkeypatch.setattr(d, "hypothesis_bases", lambda s: ["weak-language", "gentle"])
    monkeypatch.setattr(d, "family_resting", lambda s, n: n == "weak-language")
    seen = {}

    class W:
        def teacher_hypothesis(self, ctx, bases):
            seen["bases"] = bases
            raise RuntimeError("stop here")

    monkeypatch.setattr(d, "teacher_available", lambda *a: True)
    monkeypatch.setattr(d, "teacher_failed", lambda *a: None)
    try:
        d.hypothesis_step(st, W())
    except Exception:
        pass
    assert seen.get("bases") == ["gentle"]


def test_the_modus_tollens_recipe_waits_for_its_material(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    st = {"champion": {"name": "NOVA8-88M-v3-v54", "checkpoint": "x.pt"}, "history": []}
    r = d.RECIPES["modus-tollens"]
    assert r["trainer"] == "package" and not d.worth_trying(st, "modus-tollens", r, 0.0)


def test_backward_tasks_need_backward_reasoning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [json.loads(r) for r in d.backward_tasks(20, 3)]
    assert len(rows) == 20 and all(r["topic"] == "chain" for r in rows)
    from evo.learning import logic2
    assert all(logic2.check(r["prompt"]) is not None for r in rows if r["lang"] in ("sk", "en"))


def test_the_text_stops_the_practice_only_if_worse_by_more_than_0_3_twice_in_a_row():
    st = {}
    small = {"verdict": {"decision": {"lo": 0.002, "gain_percent": -0.09}}}
    big = {"verdict": {"decision": {"lo": 0.004, "gain_percent": -0.4}}}
    assert d.text_pause(st, small) is None and st["self_text_drops"] == 0
    assert d.text_pause(st, big) is None and st["self_text_drops"] == 1          # once: may be chance
    assert d.text_pause(st, small) is None and st["self_text_drops"] == 0        # the trend broke
    assert d.text_pause(st, big) is None
    assert "twice in a row" in d.text_pause(st, big)


def test_every_own_practice_cycle_goes_into_the_lessons():
    from evo.engine import lessons
    rows = [{"event": "self_result", "date": "2026-11-08 10:47", "champion": "v54", "attempt": 905, "change": "H-W4",
             "accepted": False, "text_gain": -0.09, "before": {"skills/chain/new": 0.765, A.WRITING: 0.028},
             "after": {"skills/chain/new": 0.77, "skills/chain/form": 0.73, A.WRITING: 0.064}, "better": [], "worse": []}]
    c = lessons.self_cycles(rows)[0]
    assert (c["text"], c["chain"], c["writing_state"]) == ("OK", "OK", "OK") and c["end"] == "cyklus prešiel poistkami, sudca zamietol"
    rows[0]["worse"] = ["skills/chain/new"]
    assert lessons.self_cycles(rows)[0]["chain"] == "horšie"


# ---- 8.11 patch 180: the free remote teacher (IteraCompute, the Creator)

def _reg(tmp_path, until="2099-01-01", key=True):
    from evo.learning import teacher_registry as R
    kf = tmp_path / "k.key"
    if key:
        kf.write_text("sk-test")
    data = {"router": "http://127.0.0.1:8081", "teachers": {"Remote": {
        "enabled": True, "role": "r", "domains": ["reasoning"], "languages": ["en"], "priority": 0,
        "base_url": "https://api.example.com/v1", "model_id": "qwen/qwen3.8-27b", "key_file": str(kf),
        "until": until, "free_only": True}}}
    f = tmp_path / "teachers.json"
    f.write_text(json.dumps(data))
    return R, R.TeacherRegistry.load(f)


def test_a_remote_teacher_is_off_without_its_key_or_after_its_promotion(tmp_path):
    _, reg = _reg(tmp_path, key=False)
    assert not reg.teachers["Remote"].enabled
    _, reg = _reg(tmp_path, until="2000-01-01")
    assert not reg.teachers["Remote"].enabled
    _, reg = _reg(tmp_path)
    assert reg.teachers["Remote"].enabled


def test_a_remote_teacher_is_asked_for_its_free_model_and_stops_on_any_cost(tmp_path, monkeypatch):
    import io
    R, reg = _reg(tmp_path)
    sent = {}

    def fake(req, timeout=0):
        sent["url"], sent["auth"], sent["body"] = req.full_url, req.headers.get("Authorization"), json.loads(req.data)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {"cost": sent.get("cost", 0.0)}}).encode())

    monkeypatch.setattr(R.urllib.request, "urlopen", fake)
    c = R.TeacherClient(reg, "Remote")
    assert c.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert sent["url"] == "https://api.example.com/v1/chat/completions" and sent["auth"] == "Bearer sk-test"
    assert sent["body"]["model"] == "qwen/qwen3.8-27b"
    sent["cost"] = 0.01
    with pytest.raises(R.PaidTeacherError):
        c.chat([{"role": "user", "content": "hi"}])
    assert not R.TeacherRegistry.load(tmp_path / "teachers.json").teachers["Remote"].enabled   # never again


def test_when_the_remote_teacher_does_not_answer_the_local_one_takes_over(tmp_path):
    from evo.learning import teacher_corpus as C
    from evo.learning.teacher_registry import Teacher, TeacherRegistry
    reg = TeacherRegistry("http://x", {n: Teacher(n, True, "r", ["language"], ["en"], p)
                                       for n, p in (("Itera-Qwen3.8-27B", 0), ("Qwen3.6-35B-A3B", 2))})
    asked = []

    class Cl:
        def __init__(self, r, name):
            self.name = name

        def chat_full(self, msgs, max_tokens=0):
            asked.append(self.name)
            if self.name.startswith("Itera"):
                raise TimeoutError("queue")
            return "x", ""

    tasks = [C.Task("Itera-Qwen3.8-27B", "explain", "en", f"topic {i}") for i in range(5)]
    st = C.generate(tasks, reg, out_dir=tmp_path, client_factory=Cl, log=lambda m: None)
    assert asked == ["Itera-Qwen3.8-27B", "Itera-Qwen3.8-27B", "Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B"]
    assert st["Itera-Qwen3.8-27B"]["error"] == 2


# ---- 11.11 patch 182: English hypotheses, no Chinese in the teacher texts, Groq's client name

def test_the_hypothesis_question_is_english_and_asks_for_an_english_answer():
    from evo.learning import teacher_deepseek as T
    q = T.hypothesis_question({"attempts": [{"recipe": "gentle", "gain": -0.5, "worse": ["x"]}], "deficits": []}, ["gentle"])
    assert q.startswith("You advise NOVA") and "English only" in q and "never in Chinese" in q
    assert "Navrhni" not in q and "žiadne" not in q


def test_a_teacher_text_with_chinese_is_refused():
    from evo.learning import teacher_corpus as C
    t = C.Task("Qwen3-14B", "explain", "pl", "fotosynteza")
    good = "Fotosynteza to proces, w którym rośliny wytwarzają cukry z dwutlenku węgla i wody. " * 4
    assert C.quality_check(t, good + "这是中文。")[1] == "chinese_characters"
    assert "Never use Chinese" in C.BRIEF_THINKING


def test_a_remote_teacher_sends_its_own_client_name(tmp_path, monkeypatch):
    import io
    R, reg = _reg(tmp_path)
    seen = {}

    def fake(req, timeout=0):
        seen["ua"] = req.get_header("User-agent")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok", "reasoning": "r"}}]}).encode())

    monkeypatch.setattr(R.urllib.request, "urlopen", fake)
    assert R.TeacherClient(reg, "Remote").chat_full([{"role": "user", "content": "hi"}]) == ("ok", "r")
    assert seen["ua"] == "nova-evo/1.0"


def test_the_conflict_many_recipe_is_a_long_package_that_waits_for_its_material():
    r = d.RECIPES["conflict-many"]
    assert r["trainer"] == "package" and r["steps"] == 12000 and r["needs_material"]
    assert r["material"] == "data/recipes/conflict_many"
