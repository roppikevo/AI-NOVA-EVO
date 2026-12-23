"""The Creator 18.11: a buffer of at least 10 hypotheses, asked from the teachers in turn, applied one by one."""
from evo.engine import director as d

BASE = {f"r{i}": {"flags": {"--lr": "5e-5", "--bulk-frac": "0.9", "--code-frac": "0.05"}, "steps": 3000} for i in range(30)}
EXPLAIN = {"cause": "c", "cause_kind": "forgetting", "change": "x", "metric": "m",
           "refute": {"metric": "skills/conflict/think", "min_gain": 0.05}}


class World:
    def __init__(self, fail=()):
        self.asked, self.fail, self.n = [], set(fail), 0

    def teacher_hypothesis(self, context, bases, only=None):
        self.asked.append(only)
        if only in self.fail:
            raise RuntimeError("timeout")
        self.n += 1
        return {"base": f"r{self.n}", "lr": 1e-5 * self.n, "web": 0.9, "code": 0.05, "steps": 3000 + self.n,
                "why": f"idea {self.n}", "author": f"teacher-{only}", **EXPLAIN}


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "HYP_BUFFER_PATH", tmp_path / "hypotheses.json")
    monkeypatch.setattr(d, "all_recipes", lambda st: dict(BASE))
    monkeypatch.setattr(d, "tried_on", lambda st: st.setdefault("tried_now", {}))
    monkeypatch.setattr(d, "hypothesis_bases", lambda st: list(BASE))
    monkeypatch.setattr(d, "family_resting", lambda st, n, now=None: False)
    monkeypatch.setattr(d, "hypothesis_context", lambda st, queue=None: {})
    monkeypatch.setattr(d, "log_event", lambda rec, path=None: None)
    return {"champion": {"name": "c"}}


def test_the_buffer_fills_to_ten_from_the_teachers_in_turn(tmp_path, monkeypatch):
    st = _setup(tmp_path, monkeypatch)
    w = World()
    for _ in range(10):
        d.hyp_top_up(st, w, max_asks=3)
    b = d.hyp_buffer_load()
    assert len(b["queue"]) == d.HYP_BUFFER == 10
    teachers = {t for t, _ in d.HYP_TEACHERS}
    assert set(w.asked) == teachers                         # every teacher was asked, in turn
    d.hyp_top_up(st, w, max_asks=3)
    assert len(w.asked) == 10                               # full: nobody is asked


def test_a_failing_teacher_rests_and_the_next_one_is_asked(tmp_path, monkeypatch):
    st = _setup(tmp_path, monkeypatch)
    w = World(fail={"Groq-gpt-oss-120b"})
    d.hyp_top_up(st, w, max_asks=3, teachers=d.HYP_REMOTE)
    b = d.hyp_buffer_load()
    assert w.asked[:2] == ["Groq-gpt-oss-120b", "Itera-Qwen3.8-27B"] and len(b["queue"]) >= 1
    assert b["paused"]["Groq-gpt-oss-120b"] > 0
    d.hyp_top_up(st, w, max_asks=2, teachers=d.HYP_REMOTE)
    assert "Groq-gpt-oss-120b" not in w.asked[3:]          # it rests


def test_hypotheses_are_applied_oldest_first_and_tried_ones_drop_out(tmp_path, monkeypatch):
    st = _setup(tmp_path, monkeypatch)
    w = World()
    d.hyp_top_up(st, w, max_asks=3)
    q = [e["name"] for e in d.hyp_buffer_load()["queue"]]
    st["tried_now"][q[1]] = {"outcome": "rejected"}         # tried meanwhile (e.g. by another way)
    assert d.hyp_pop(st)["name"] == q[0]
    assert d.hyp_pop(st)["name"] == q[2]
    assert d.hyp_pop(st) is None


def test_while_every_family_rests_the_buffer_still_fills_and_waits(tmp_path, monkeypatch):
    st = _setup(tmp_path, monkeypatch)
    resting = {"on": True}
    monkeypatch.setattr(d, "family_resting", lambda s, n, now=None: resting["on"])
    w = World()
    d.hyp_top_up(st, w, max_asks=3)
    assert len(d.hyp_buffer_load()["queue"]) == 3          # asked and kept although the family rests
    for _ in range(10):
        d.hyp_top_up(st, w, max_asks=3)
    assert len(d.hyp_buffer_load()["queue"]) == 2 * d.HYP_BUFFER   # waiting ones fill at most twice the target
    assert d.hyp_pop(st) is None                           # not applied while it rests
    resting["on"] = False
    assert d.hyp_pop(st) is not None                       # its turn comes


# ---- 21.11 (the Creator): every new hypothesis explains itself and differs clearly from the ones before it

def test_a_hypothesis_that_only_nudges_numbers_is_refused(tmp_path, monkeypatch):
    st = _setup(tmp_path, monkeypatch)

    class Nudger(World):
        def teacher_hypothesis(self, context, bases, only=None):
            self.n += 1
            return {"base": "r1", "lr": 5e-5 * (1 + self.n / 10), "web": 0.9, "code": 0.05, "steps": 3000 + 100 * self.n,
                    "author": f"teacher-{only}", **EXPLAIN}
    w = Nudger()
    for _ in range(5):
        d.hyp_top_up(st, w, max_asks=3)
    q = d.hyp_buffer_load()["queue"]
    assert len(q) == 1 and w.n == 15                       # the first one kept, the 14 nudges after it refused


def test_one_family_fills_the_buffer_at_most_three_times(tmp_path, monkeypatch):
    st = _setup(tmp_path, monkeypatch)

    class Far(World):
        def teacher_hypothesis(self, context, bases, only=None):
            self.n += 1
            return {"base": "r1", "lr": 1e-6 * 3 ** self.n, "web": 0.9, "code": 0.05, "steps": int(1000 * 2 ** self.n),
                    "author": f"teacher-{only}", **EXPLAIN}
    w = Far()
    for _ in range(5):
        d.hyp_top_up(st, w, max_asks=3)
    assert len(d.hyp_buffer_load()["queue"]) == d.HYP_PER_FAMILY == 3


def test_the_teacher_is_shown_what_waits_and_what_failed_with_its_cause(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "HYP_BUFFER_PATH", tmp_path / "hypotheses.json")
    failed = {"parent": "think-logic", "steps": 3000, "cause": "the deep case is never in the material",
              "flags": {"--lr": "5e-5", "--bulk-frac": "0.85", "--code-frac": "0.02"}}
    st = {"champion": {"name": "c"}, "own_recipes": {"hyp:think-logic~a": failed},
          "tried": {"c": {"hyp:think-logic~a": {"outcome": "rejected", "gain": 0.1}, "gentle": {"outcome": "rejected"}}},
          "history": [{"champion": "c", "recipe": "hyp:think-logic~a", "abilities": {"worse": ["skills/deduction/think"]}}]}
    monkeypatch.setattr(d, "all_recipes", lambda s: {**s["own_recipes"]})
    queue = [{"recipe": {**failed, "parent": "conflict-think", "cause": "too few steps"}}]
    av = d.hypothesis_avoid(st, queue)
    assert [x["base"] for x in av] == ["think-logic", "conflict-think"]
    assert "worse skills/deduction/think" in av[0]["result"] and av[1]["result"] == "waiting in the queue"
    from evo.learning import teacher_deepseek as T
    q = T.hypothesis_question({"attempts": [], "deficits": [], "avoid": av}, ["think-logic"])
    assert "the deep case is never in the material" in q and "too few steps" in q and "CAUSE" in q
    assert '"refute"' in q and "differ CLEARLY" in q
