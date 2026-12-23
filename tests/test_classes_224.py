"""Patch 224 (the Creator 25.11 19:02-19:08): the run of classes of errors under a sealed policy."""
import json
from pathlib import Path

from evo.engine import classes as K
from evo.engine import director as d
from tests.test_director import FakeWorld, fresh, home  # noqa: F401


def entry(right, n=200):
    c = "1" * right + "0" * (n - right)
    return {"correct": c, "n": n, "accuracy": round(right / n, 4), "cut": 0.0}


def test_the_sets_of_a_class_and_the_items_are_what_they_say():
    assert K.probe_sets("d1", K.POLICY) == ["d1", "d0", "deduction", "recall-form"]
    assert K.probe_sets("d2", K.POLICY) == ["d2", "d1", "d0", "deduction", "recall-form"]
    assert K.probe_sets("recall-form", K.POLICY) == ["recall-form", "d0", "deduction"]
    items = K.pool("d1", 20)
    assert len(items) == 20 and all(K.feats(it)["depth"] == 1 and K.feats(it)["flips"] == 1 for it in items)
    starts = {K.feats(it)["start"] for it in K.pool("d1")}
    assert starts == {"on", "off"}                                      # both ways of the one change
    off = K.pool("start-off", 20)
    assert all(K.feats(it)["start"] == "off" and K.feats(it)["depth"] >= 1 for it in off)
    from evo.engine import abilities as A
    judge = {it["prompt"] for s in A.THINK_STARTS for it in A.think_items(A.THINK_N, s)}
    assert not judge & {it["prompt"] for it in items}


def test_the_material_is_the_class_only_with_the_traps(monkeypatch):
    base = {"d1": entry(100)}
    rows, count = K.material_rows("d1", base, 120, 5)
    assert len(rows) == 120 and set(count["depth"]) == {"1"}
    for side in ("against", "start"):
        on, off = count[side].get("on", 0), count[side].get("off", 0)
        assert abs(on - off) <= 0.2 * len(rows), (side, count[side])


def test_the_policy_is_sealed_into_the_run(home, monkeypatch):
    st = fresh()
    run = K.start_run(st)
    fp = run["fingerprint"]
    monkeypatch.setitem(K.POLICY["budget"], "no_move", 99)
    assert run["policy"]["budget"]["no_move"] == 3 and run["fingerprint"] == fp != K.fingerprint(K.POLICY)


def test_a_probe_moves_only_with_the_class_and_falls_with_any_anchor():
    base = {"d1": entry(100), "d0": entry(150), "deduction": entry(190)}
    better = {**base, "d1": entry(130)}
    r = K.decide(base, better, "d1", K.POLICY)
    assert r["moved"] and not r["fell"] and r["judge"]
    worse = {**better, "deduction": entry(170)}
    r = K.decide(base, worse, "d1", K.POLICY)
    assert r["moved"] and r["fell"] == ["deduction"] and not r["judge"]
    assert not K.decide(base, base, "d1", K.POLICY)["judge"]
    noise = {**better, "d0": entry(145)}                                # 2.5 points down: the noise, no anchor fell
    r = K.decide(base, noise, "d1", K.POLICY)
    assert r["judge"] and not r["fell"]
    low = {"d1": entry(100), "d0": entry(112), "deduction": entry(190)}  # 0.56: its lower bound under 0.50
    r = K.decide(low, {**low, "d1": entry(130), "d0": entry(110)}, "d1", K.POLICY)
    assert r["fell"] == ["d0"]


class RunWorld(FakeWorld):
    def __init__(self, probes, verdicts=()):
        super().__init__(verdicts)
        self.probes, self.probed = probes, []

    def run(self, cmd, timeout_h, nice=0):
        rc, tail = super().run(cmd, timeout_h, nice)
        if "evo.learning.package_train" in cmd and self.rc == 0:
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"weights")
        return rc, tail

    def probe(self, checkpoint, cls, policy=None):
        self.probed.append((checkpoint, cls))
        champ = "challengers" not in str(checkpoint)
        got = self.probes(cls, champ)
        return {s: got[s] for s in K.probe_sets(cls, policy or K.POLICY) if s in got}


def setup_run(home, monkeypatch, second=False):
    monkeypatch.setattr(d, "gpu_is_free", lambda w: True)
    if not second:                                 # the 224-1 run alone: the 225 run would follow a block
        monkeypatch.setattr(d, "run_start_225", lambda st: False)
    monkeypatch.setattr(K, "LOG", home / "evo/director/classes.jsonl")
    monkeypatch.setattr(K, "REG_CORE", home / "evo/director/register_core.jsonl")
    monkeypatch.setattr(K, "REG_MECH", home / "evo/director/register_mechanism.jsonl")
    monkeypatch.setattr(K, "material_rows", lambda cls, base, n, seed, *a: (['{"text": "x"}'] * 600, {"depth": {"1": 600}}))
    monkeypatch.setattr(d, "curriculum_material", lambda st, rows, seed, **k: "data/drive_v1/curriculum")
    monkeypatch.setattr(d, "hyp_pop", lambda st: None)


def champ_probe(cls, champ):
    return {"d0": entry(160), "d1": entry(100), "d2": entry(90), "d3": entry(80), "start-off": entry(80),
            "start-on": entry(110), "deduction": entry(190), "recall-form": entry(150)}


def test_the_run_opens_depth_1_refuses_the_bad_recipe_and_blocks_after_three_without_a_move(home, monkeypatch):
    setup_run(home, monkeypatch)
    w = RunWorld(champ_probe)                                 # the challenger never moves
    st = fresh()
    whats = [d.cycle(st, w) for _ in range(5)]
    run = st["curriculum"]["run"]
    assert run["active"] == "d1" and run["status"] == "blocked" and "bez posunu" in run["blocked"]["why"]
    assert [x.startswith("run:self:class-d1-") for x in whats] == [True, True, True, False, False]
    assert "zaklad" in whats[0] and "jemny" in whats[1]                 # the gentle one only after the base moved nothing
    assert whats[3:] == ["run_blocked", "run_blocked"] and not w.judged          # never judged, the card then stands
    mech = [json.loads(l) for l in (home / "evo/director/register_mechanism.jsonl").read_text().splitlines()]
    assert mech[0]["recipe"] == "hyp:skuska-mimo-triedy" and mech[0]["end"] == "učiteľ mimo triedy"
    assert sum(m["end"] == "trieda sa nepohla" for m in mech) == 3
    core = [json.loads(l) for l in (home / "evo/director/register_core.jsonl").read_text().splitlines()]
    assert core[0]["class"] == "d1" and core[0]["errors"] == 100


def test_an_anchor_down_twice_blocks_and_the_recipe_is_marked_for_the_large_core(home, monkeypatch):
    setup_run(home, monkeypatch)

    def probes(cls, champ):
        p = champ_probe(cls, champ)
        return p if champ else {**p, "d1": entry(140), "d0": entry(130)}
    w = RunWorld(probes)
    st = fresh()
    d.cycle(st, w), d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert run["status"] == "blocked" and "zahodené" in run["blocked"]["why"] and not w.judged
    mech = [json.loads(l) for l in (home / "evo/director/register_mechanism.jsonl").read_text().splitlines()]
    assert [m["large_core"] for m in mech if m["end"] == "kotva padla"] == ["nespúšťať", "nespúšťať"]


def test_a_move_goes_to_the_judge_a_refusal_retires_the_recipe_an_acceptance_closes_after_probation(home, monkeypatch):
    setup_run(home, monkeypatch)

    def probes(cls, champ):
        p = champ_probe(cls, champ)
        return p if champ else {**p, "d1": entry(140)}
    w = RunWorld(probes, verdicts=[False, True])
    st = fresh()
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert len(w.judged) == 1 and run["recipe"] == 1 and run["status"] == "open"
    d.cycle(st, w)
    assert len(w.judged) == 2 and run["status"] == "probation" and "d1" in run["closed"] and st["probation"]
    assert d.cycle(st, w).startswith("probation")
    nxt = d.cycle(st, w)                                   # the new champion's entrance: d1 now holds (p 140) -> d2
    assert run["active"] in ("d1", "d2") and nxt.startswith("run")


def test_a_crash_is_repeated_once_and_never_counted(home, monkeypatch):
    setup_run(home, monkeypatch)
    w = RunWorld(champ_probe)
    w.rc = 1
    st = fresh()
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert run["status"] == "open" and run["no_move"] == 0 and run["crash_repeats"] == 1
    d.cycle(st, w)
    assert run["status"] == "blocked" and "technická" in run["blocked"]["why"]


def test_every_class_holding_ends_the_run(home, monkeypatch):
    setup_run(home, monkeypatch)
    w = RunWorld(lambda cls, champ: {s: entry(190) for s in K.POLICY["order"] + ["start-on", "deduction"]})
    st = fresh()
    assert d.cycle(st, w) == "run_ended" and st["curriculum"]["run"]["status"] == "ended"


def test_a_teacher_hypothesis_enters_only_naming_the_open_class_and_an_anchor():
    run = {"active": "d1", "policy": K.POLICY}
    assert not K.teacher_admits(run, {"metric": "skills/recall/form"})[0]
    assert not K.teacher_admits(run, {"class": "d1"})[0]
    assert K.teacher_admits(run, {"class": "d1", "anchor": "deduction"})[0]


def test_a_world_without_the_probe_never_starts_a_run(home, monkeypatch):
    monkeypatch.setattr(d, "gpu_is_free", lambda w: True)
    st = fresh()
    d.cycle(st, FakeWorld())
    assert "run" not in (st.get("curriculum") or {})


def test_a_first_class_other_than_depth_1_runs_nothing(home, monkeypatch):
    setup_run(home, monkeypatch)
    w = RunWorld(lambda cls, champ: {**champ_probe(cls, champ), "d0": entry(100)})
    st = fresh()
    assert d.cycle(st, w) == "run_blocked"
    run = st["curriculum"]["run"]
    assert run["active"] == "d0" and "nie d1" in run["blocked"]["why"] and not any("package_train" in c for c in w.cmds)


def test_the_policy_says_what_its_words_mean():
    df = K.POLICY["definitions"]
    assert "nie bodový odhad" in df["holds"] and "anchor_noise" in df["anchor_fell"] and "oba smery" in df["d1"]
