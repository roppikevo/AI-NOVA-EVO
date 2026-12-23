"""The DeepSeek teacher (the Creator 22.10): its proposals and its tasks are recorded as the teacher's, its tasks pass
the same external checker as the core's own, the answers come from the solver - and when the site fails, the director
goes on without it."""

import json
from pathlib import Path

from evo.engine import director as d
from evo.learning import logic2
from evo.learning import teacher_deepseek as T

import pytest


@pytest.fixture(autouse=True)
def web_teacher_on(monkeypatch):
    """These tests are about the web teacher itself; on the server it is paused (DEEPSEEK_WEB, 24.10)."""
    monkeypatch.setattr(d, "DEEPSEEK_WEB", True)

PROBLEM = {"description": "reťaze pravidiel (nové úlohy)", "last": {"accuracy": 0.42}, "tried": ["practice"],
           "failed_hypotheses": [{"strategy": "practice", "gain": 0.01}], "class": "mastery"}
DIAG = {"patterns": [{"feature": "mode", "value": "backward", "error_rate": 0.8, "elsewhere": 0.3, "items": 60, "z": 5.0}],
        "confidently_wrong": 0.6}


def test_the_teacher_gets_the_cores_evidence_and_only_causes_that_may_still_be_tested():
    q = T.propose_question(PROBLEM, DIAG, ["longer", "focus-errors"])
    assert "42%" in q and "mode = backward" in q and "practice" in q and "- longer:" in q and "- gentle:" not in q
    seen = []

    def ask(question, purpose):
        seen.append(purpose)
        return 'Myslím, že: {"cause": "focus-errors", "why": "chyby sú pri usudzovaní späť", "rule": "Použi obmenu."}'
    got = T.propose(ask, PROBLEM, DIAG, ["longer", "focus-errors"])
    assert got == {"cause": "focus-errors", "why": "chyby sú pri usudzovaní späť", "rule": "Použi obmenu.", "author": T.AUTHOR}
    assert seen and seen[0].startswith("návrh príčiny")


def test_a_cause_that_is_not_allowed_is_not_taken():
    assert T.parse_proposal('{"cause": "practice", "why": "x"}', ["longer"]) is None
    assert T.parse_proposal("bez JSON", ["longer"]) is None
    try:
        T.propose(lambda q, p: '{"cause": "nonsense"}', PROBLEM, DIAG, ["longer"])
        raise AssertionError("must raise")
    except ValueError:
        pass


def _good_lines(n, lang="sk", start=0):
    out = []
    L = "ABCDEFGHJKLMNP"
    for i in range(start, start + n):
        a, b, c = L[i % 14], L[(i + 3) % 14], L[(i + 7) % 14]
        if lang == "sk":
            out.append(f"{i + 1}. Ak lampa {a} svieti, lampa {b} svieti. Ak lampa {b} svieti, lampa {c} nesvieti. Lampa {a} svieti. Svieti lampa {c}?")
        else:
            out.append(f"- If lamp {a} is on, lamp {b} is on. If lamp {b} is on, lamp {c} is off. Lamp {c} is on. Is lamp {a} on?")
    return out


def test_teacher_tasks_pass_the_external_checker_and_the_answer_is_the_solvers():
    calls = []

    def ask(question, purpose):
        calls.append(question)
        lang = "sk" if "Napíš" in question else "en"
        bad = ["Toto je úloha bez formátu.", "Ak lampa A svieti, lampa B svieti. Lampa A svieti. Svieti lampa Z?"]
        return "\n".join(_good_lines(6, lang, start=len(calls) * 6) + bad + ["Odpoveď: áno"])

    r = T.write_tasks(ask, n=10, max_requests=5, balance=False)
    assert len(r["kept"]) == 10 and r["requests"] == 2
    for c in r["kept"]:
        again = logic2.check(c["prompt"])
        assert again and again["answer"] == c["answer"]                # the solver's answer, not the teacher's
        assert c["author"] == T.AUTHOR and c["help"] == T.HELP
    sk = [c for c in r["kept"] if c["struct"]["lang"] == "sk"]
    assert sk and all(c["answer"] == "no" for c in sk)                 # A on -> B on -> C off
    assert any(not x["accepted"] for x in r["log"])                     # the malformed lines are refused and logged


def test_reserved_items_are_never_taken_from_the_teacher():
    from evo.learning import skills

    reserved = skills.exam_items("chain", 3)
    r = T.write_tasks(lambda q, p: "\n".join(it["prompt"] for it in reserved), n=5, max_requests=1, balance=False)
    assert r["kept"] == []


def test_two_failures_of_the_site_in_a_row_end_the_writing():
    def ask(question, purpose):
        raise RuntimeError("not signed in")
    r = T.write_tasks(ask, n=10, max_requests=10)
    assert r["requests"] == 2 and r["kept"] == [] and all("error" in x for x in r["log"])


def test_write_and_save_keeps_the_origin(tmp_path):
    s = T.write_and_save(lambda q, p: "\n".join(_good_lines(5, "sk" if "Napíš" in q else "en")), tmp_path / "t", n=4,
                         max_requests=2)
    assert s["kept"] == 2 and s["author"] == T.AUTHOR            # every line answers "no": at most 40 % of n (as for the core)
    assert any(x.get("over_quota") for x in map(json.loads, (tmp_path / "t/origin.jsonl").read_text().splitlines()))
    rows = [json.loads(l) for l in (tmp_path / "t/material.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(r["source"] == T.AUTHOR for r in rows)
    assert json.loads((tmp_path / "t/summary.json").read_text())["kept"] == 2


# ------------------------------------------------------------------ in the director

def test_the_rules_the_core_and_the_teacher_take_turns_and_are_counted_apart(tmp_path, monkeypatch):
    from evo.engine import initiative as I
    from tests.test_director import AbilityWorld, _board, fresh  # noqa: F401
    monkeypatch.chdir(tmp_path)
    for name in ("DIR", "STATE", "LOG", "STOP", "REPORT"):
        monkeypatch.setattr(d, name, tmp_path / "evo/director" / Path(str(getattr(d, name))).relative_to("evo/director"))
    monkeypatch.setattr(d, "OUTBOX", tmp_path / "outbox")
    monkeypatch.setattr(d, "gpu_is_free", lambda w: True)
    monkeypatch.setattr("evo.learning.drive.build_material", lambda targets, strategy, root=None, seed=0, **kw: Path(f"data/drive_v1/{strategy}"))

    class TeacherWorld(AbilityWorld):
        def core_rank(self, checkpoint, problem, diag, allowed):
            return [(s, float(i)) for i, s in enumerate(allowed)]
        def teacher_rank(self, problem, diag, allowed):
            return {"cause": allowed[-1], "why": "tak", "rule": "pravidlo", "author": "teacher-deepseek"}

    champ = _board({"skills/ordering/new": 0.3})
    w = TeacherWorld(champ, [champ] * 4, verdicts=[False] * 4)
    st = fresh()
    st["teacher_tried"] = {st["champion"]["name"]: {"date": "x"}}       # this test is about the proposals only
    [d.cycle(st, w) for _ in range(3)]
    events = [json.loads(l) for l in (tmp_path / "evo/director/log.jsonl").read_text().splitlines()]
    props = [e["proposal"] for e in events if e["event"] == "drive"]
    assert [p["author"] for p in props[:3]] == ["core-structured", "programmed", "teacher-deepseek"]
    t = props[2]
    assert t["help"] == I.TEACHER_HELP and "učiteľ DeepSeek" in t["cause"] and t["teacher"] == {"why": "tak", "rule": "pravidlo"}
    summary = I.authors_summary(json.loads((tmp_path / "evo/director/problems.json").read_text()))
    assert "teacher-deepseek" in summary


def test_a_failing_teacher_pauses_and_the_rules_propose_instead(tmp_path, monkeypatch):
    from tests.test_director import AbilityWorld, _board, fresh  # noqa: F401
    monkeypatch.chdir(tmp_path)
    for name in ("DIR", "STATE", "LOG", "STOP", "REPORT"):
        monkeypatch.setattr(d, name, tmp_path / "evo/director" / Path(str(getattr(d, name))).relative_to("evo/director"))
    monkeypatch.setattr(d, "OUTBOX", tmp_path / "outbox")
    monkeypatch.setattr(d, "gpu_is_free", lambda w: True)
    monkeypatch.setattr("evo.learning.drive.build_material", lambda targets, strategy, root=None, seed=0, **kw: Path(f"data/drive_v1/{strategy}"))

    class Broken(AbilityWorld):
        def teacher_rank(self, problem, diag, allowed):
            raise RuntimeError("not signed in - run login first")

    champ = _board({"skills/ordering/new": 0.3})
    w = Broken(champ, [champ] * 2, verdicts=[False] * 2)
    st = fresh()
    st["initiative_next"] = "teacher-deepseek"
    d.cycle(st, w)
    events = [json.loads(l) for l in (tmp_path / "evo/director/log.jsonl").read_text().splitlines()]
    assert any(e["event"] == "teacher_error" for e in events)
    assert [e["proposal"]["author"] for e in events if e["event"] == "drive"] == ["programmed"]
    assert st["teacher_off_until"] > 0 and st["initiative_next"] == "core-structured"


class TasksWorld:
    pass


def test_the_teacher_writes_practice_once_per_champion_and_the_judge_decides(tmp_path, monkeypatch):
    from tests.test_director import FakeWorld, _replay, fresh
    monkeypatch.chdir(tmp_path)
    for name in ("DIR", "STATE", "LOG", "STOP", "REPORT"):
        monkeypatch.setattr(d, name, tmp_path / "evo/director" / Path(str(getattr(d, name))).relative_to("evo/director"))
    monkeypatch.setattr(d, "OUTBOX", tmp_path / "outbox")
    monkeypatch.setattr("evo.learning.drive.build_material",
                        lambda targets, strategy, root=None, seed=0, **kw: _replay(Path("data/drive_v1/replay")))

    class W(FakeWorld):
        calls = 0

        def teacher_tasks(self, out, n, max_requests, pattern=None, seed=0):
            W.calls += 1
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            rows = [json.dumps({"lang": "sk", "prompt": f"Úloha {i}?", "text": "nie", "source": T.AUTHOR}) for i in range(300)]
            (out / "material.jsonl").write_text("\n".join(rows) + "\n")
            return {"kept": 300, "requests": 25, "lines": 360, "yield": 0.83, "own_share": 0.9, "author": T.AUTHOR}

    st, w = fresh(), W(verdicts=[False])
    assert d.teacher_step(st, w) == "teacher:teacher:chain" and W.calls == 1
    train = next(c for c in w.cmds if "--out-checkpoint" in c)
    mix = train[train.index("--focus") + 1][4:]
    rows = Path(mix, "material.jsonl").read_text().splitlines()
    assert sum(T.AUTHOR in r for r in rows) == 300 and any('"replay"' in r for r in rows)
    ev = [json.loads(l) for l in d.LOG.read_text().splitlines()]
    assert any(e["event"] == "teacher" and e["author"] == "teacher-deepseek" for e in ev)
    assert d.teacher_step(st, w) is None and W.calls == 1                 # once per champion


def test_without_an_answer_from_the_site_nothing_is_trained_and_the_teacher_pauses(tmp_path, monkeypatch):
    from tests.test_director import FakeWorld, fresh
    monkeypatch.chdir(tmp_path)
    for name in ("DIR", "STATE", "LOG", "STOP", "REPORT"):
        monkeypatch.setattr(d, name, tmp_path / "evo/director" / Path(str(getattr(d, name))).relative_to("evo/director"))
    monkeypatch.setattr(d, "OUTBOX", tmp_path / "outbox")

    class W(FakeWorld):
        def teacher_tasks(self, out, n, max_requests, pattern=None, seed=0):
            return {"kept": 0, "requests": 2, "lines": 0, "yield": 0.0}

    st, w = fresh(), W()
    assert d.teacher_step(st, w) is None and not any("--out-checkpoint" in c for c in w.cmds)
    assert st["teacher_off_until"] > 0
    assert d.teacher_step(st, w) is None                                   # paused: not asked again at once


def test_a_hypothesis_of_the_teacher_is_kept_inside_the_safe_ranges():
    bases = ["gentle", "code"]
    h = T.parse_hypothesis('Návrh: {"base": "gentle", "lr": 0.01, "steps": 99999, "web": 0.2, "code": 0.05, "why": "x"}', bases)
    assert h["lr"] == T.HYP_RANGES["lr"][1] and h["steps"] == 12000 and h["web"] == 0.5 and h["code"] == 0.05
    assert T.parse_hypothesis('{"base": "unknown", "lr": 1e-5, "steps": 3000, "web": 0.9, "code": 0.05}', bases) is None
    q = T.hypothesis_question({"attempts": [{"recipe": "gentle", "gain": 0.2, "worse": ["skills/flaw/new"]}],
                                "deficits": [{"metric": "skills/chain/new", "now": 0.4}]}, bases)
    assert "gentle" in q and "skills/flaw/new" in q and "JSON" in q
    got = T.hypothesize(lambda q, why: '{"base": "code", "lr": 3e-5, "steps": 5000, "web": 0.9, "code": 0.1, "cause": "c", "cause_kind": "forgetting", "change": "x", "metric": "m", "refute": {"metric": "skills/conflict/think", "min_gain": 0.05}}', {}, bases)
    assert got["author"] == T.AUTHOR and got["base"] == "code"


def test_a_paused_web_teacher_is_never_asked(monkeypatch):
    monkeypatch.setattr(d, "DEEPSEEK_WEB", False)

    class W:
        def teacher_tasks(self, *a, **k):
            raise AssertionError("asked")

        def teacher_rank(self, *a, **k):
            raise AssertionError("asked")

        def teacher_hypothesis(self, *a, **k):
            return {}
    st = {"champion": {"name": "X"}}
    assert not d.teacher_available(st, W(), "teacher_tasks") and not d.teacher_available(st, W(), "teacher_rank")
    assert d.teacher_available(st, W(), "teacher_hypothesis")              # hypotheses come from the local teachers


def test_the_local_teachers_are_asked_in_order_and_the_card_is_given_back(tmp_path, monkeypatch):
    from evo.learning import teacher_registry as R

    monkeypatch.chdir(tmp_path)
    asked, unloaded = [], []

    class Client:
        def __init__(self, reg, name, timeout=0):
            self.name = name

        def chat_full(self, messages, temperature=0.7, max_tokens=1024):
            asked.append(self.name)
            assert max_tokens == d.HYP_MAX_TOKENS == 4096          # 23.11: room for the reasoning and the whole JSON
            assert messages[0]["content"].endswith("/no_think")
            if self.name in ("Qwen3.6-35B-A3B", "Qwen3.8-27B"):
                return "", "thinking only, no JSON"                  # 24.10: all tokens spent on thinking
            return "", '{"base": "gentle", "lr": 3e-5, "steps": 4000, "web": 0.95, "code": 0.03, "why": "w", "cause": "c", "cause_kind": "forgetting", "change": "x", "metric": "m", "refute": {"metric": "skills/conflict/think", "min_gain": 0.05}}'

    monkeypatch.setattr(R, "TeacherClient", Client)
    w = d.World(tmp_path)
    monkeypatch.setattr(w, "unload_teachers", lambda: unloaded.append(1))
    h = w.teacher_hypothesis({"attempts": [], "deficits": []}, ["gentle"])
    # 7.11: the model the router already holds is asked first
    assert asked == ["Qwen3.6-35B-A3B", "Qwen3.8-27B", "Qwen3-14B"] and h["author"] == "teacher-Qwen3-14B" and unloaded
    assert (tmp_path / "data/teacher_local/qa.jsonl").exists()


def test_a_hypothesis_written_in_chinese_is_refused_and_asked_again_in_english():
    bases = ["code"]
    zh = '{"base": "code", "lr": 3e-5, "steps": 5000, "web": 0.9, "code": 0.1, "why": "\u56e0\u4e3a"}'
    en = '{"base": "code", "lr": 3e-5, "steps": 5000, "web": 0.9, "code": 0.1, "why": "because", "cause": "c", "cause_kind": "forgetting", "change": "x", "metric": "m", "refute": {"metric": "skills/conflict/think", "min_gain": 0.05}}'
    assert T.parse_hypothesis(zh, bases) is None
    asked = []
    answers = iter([zh, en])
    got = T.hypothesize(lambda q, why: (asked.append(q), next(answers))[1], {}, bases)
    assert got["why"] == "because" and len(asked) == 2 and T.NO_CHINESE in asked[1]
    answers = iter([zh, zh])
    with pytest.raises(ValueError, match="Chinese twice"):
        T.hypothesize(lambda q, why: next(answers), {}, bases)


def test_the_teacher_is_told_the_core_can_think():
    q = T.hypothesis_question({"attempts": [], "deficits": []}, ["think-logic"])
    assert "<think>" in q and "/think" in q and "2000-4000 steps" in q


# ---- 21.11 (the Creator): a hypothesis explains itself and differs clearly from the ones before it

def test_a_hypothesis_without_its_cause_or_too_close_is_asked_again_then_refused():
    bases = ["code", "gentle"]
    bare = '{"base": "code", "lr": 3e-5, "steps": 5000, "web": 0.9, "code": 0.1}'
    full = bare[:-1] + ', "cause": "c", "cause_kind": "forgetting", "change": "x", "metric": "m", "refute": {"metric": "skills/conflict/think", "min_gain": 0.05}}'
    asked, answers = [], iter([bare, full])
    got = T.hypothesize(lambda q, why: (asked.append(q), next(answers))[1], {}, bases)
    assert got["cause"] == "c" and got["refute"]["min_gain"] == 0.05 and "REFUSED" in asked[1] and "cause" in asked[1]
    avoid = [{"base": "code", "lr": 2.5e-5, "steps": 4000, "web": 0.9, "code": 0.1}]      # only numbers nudged
    with pytest.raises(ValueError, match="refused twice"):
        T.hypothesize(lambda q, why: full, {"avoid": avoid}, bases)
    far = full.replace('"lr": 3e-5', '"lr": 9e-5').replace('"steps": 5000', '"steps": 9000')
    assert T.hypothesize(lambda q, why: far, {"avoid": avoid}, bases)["lr"] == 9e-5       # two settings far: kept
    other = full.replace('"base": "code"', '"base": "gentle"')
    assert T.hypothesize(lambda q, why: other, {"avoid": avoid}, bases)["base"] == "gentle"  # another family: kept
