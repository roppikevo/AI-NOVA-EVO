"""Patch 225 (the Creator 26.11 15:30): the second run - one recipe "mix" (1/5 of the lighter neighbour the champion
answered right), the probe at 1000, 2000 and 4000 steps, an anchor under the hold falls only by a drop."""
import json
from pathlib import Path

from evo.engine import classes as K
from evo.engine import director as d
from tests.test_classes_224 import RunWorld, champ_probe, entry, setup_run
from tests.test_director import fresh, home  # noqa: F401


def test_the_second_policy_changes_only_the_mix_and_says_so():
    p = K.POLICY_2
    assert [r["id"] for r in p["recipes"]] == ["mix"] and p["recipes"][0]["lr"] == "5e-5"
    assert p["recipes"][0]["neighbour_share"] == 0.2 and p["recipes"][0]["probe_at"] == [1000, 2000]
    assert p["order"] == K.POLICY["order"] and p["anchors"] == K.POLICY["anchors"] and p["hold"] == 0.5
    assert p["budget"] == {"thrown_in_a_row": 1, "no_move": 1}
    assert K.fingerprint(p) != K.fingerprint(K.POLICY) and "správne" in p["definitions"]["mix"]


def test_an_anchor_that_never_held_falls_only_by_a_drop():
    base = {"d1": entry(100), "d0": entry(150), "deduction": entry(190), "recall-form": entry(66)}
    now = {**base, "d1": entry(130), "recall-form": entry(68)}
    assert K.decide(base, now, "d1", K.POLICY)["fell"] == ["recall-form"]        # the 224-1 rule: 0.33 -> 0.34 "fell"
    assert K.decide(base, now, "d1", K.POLICY_2)["judge"]
    assert K.decide(base, {**now, "recall-form": entry(56)}, "d1", K.POLICY_2)["fell"] == ["recall-form"]   # -5 points


def test_the_mix_is_a_fifth_of_the_neighbour_like_its_right_answers():
    base = {"d1": entry(100, 155), "d0": entry(150)}
    rows, count = K.material_rows("d1", base, 100, 3, "d0", 0.2)
    depths = [json.loads(r)["depth"] for r in rows]
    assert len(rows) == 100 and depths.count(0) == 20 and depths.count(1) == 80
    assert count["neighbour"] == {"class": "d0", "rows": 20, "depth": {"0": 20}}
    probe = {it["prompt"] for c in ("d0", "d1") for it in K.pool(c)}
    assert not probe & {json.loads(r)["prompt"] for r in rows}


class StagedWorld(RunWorld):
    """A package training that pauses at --pause-at and goes on with --resume, as package_train does."""
    def __init__(self, probes, verdicts=()):
        super().__init__(probes, verdicts)
        self.step, self.trained = 0, []

    def run(self, cmd, timeout_h, nice=0):
        if "evo.learning.package_train" not in cmd:
            return super().run(cmd, timeout_h, nice)
        self.cmds.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        if "--resume" not in cmd:
            self.step = 0
        pauses = [int(x) for x in cmd[cmd.index("--pause-at") + 1].split(",")] if "--pause-at" in cmd else []
        ahead = [p for p in pauses if p > self.step]
        if ahead:
            self.step = ahead[0]
            Path(f"{out}.s{self.step}.pt").write_bytes(b"w")
            Path(f"{out}.resume").write_bytes(b"s")
        else:
            self.step = int(cmd[cmd.index("--steps") + 1])
            out.write_bytes(b"weights")
        self.trained.append(self.step)
        return 0, "ok"


def start_second(home, monkeypatch, w):
    setup_run(home, monkeypatch, second=True)
    st = fresh()
    d.curriculum_state(st)["run_224_started"] = "x"
    old = K.start_run(st)
    old.update({"status": "blocked", "active": "d1", "blocked": {"why": "2 zahodené"}})
    return st


def test_the_second_run_starts_after_the_first_blocked_and_keeps_it(home, monkeypatch):
    w = StagedWorld(champ_probe)
    st = start_second(home, monkeypatch, w)
    d.cycle(st, w)
    c = st["curriculum"]
    assert c["run"]["policy"]["version"] == "224-2" and c["runs"][0]["policy"]["version"] == "224-1"
    assert c["run"]["fingerprint"] == K.fingerprint(K.POLICY_2)


def test_an_anchor_down_at_1000_steps_stops_the_training_and_ends_the_curriculum(home, monkeypatch):
    def probes(cls, champ):
        return champ_probe(cls, champ)
    w = StagedWorld(probes)
    orig = w.probe

    def probe(checkpoint, cls, policy=None):
        got = orig(checkpoint, cls, policy)
        if ".s1000" in str(checkpoint):
            got = {**got, "d0": entry(140)}                           # depth 0 down 10 points at the first pause
        return got
    w.probe = probe
    st = start_second(home, monkeypatch, w)
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert w.trained == [1000] and not w.judged                        # the rest of the steps never trained
    assert run["status"] == "blocked" and "neudržia" in run["outcome"] and "koniec kurikula" in run["outcome"]
    assert not list(Path("evo/director/challengers").glob("*.s*.pt")) and not list(Path("evo/director/challengers").glob("*.resume"))


def test_held_at_the_pauses_moved_at_the_end_goes_to_the_judge(home, monkeypatch):
    def probes(cls, champ):
        p = champ_probe(cls, champ)
        return p if champ else {**p, "d1": entry(115)}                 # the pauses: not moved yet - no reason to stop
    w = StagedWorld(probes)
    orig = w.probe

    def probe(checkpoint, cls, policy=None):
        got = orig(checkpoint, cls, policy)
        if "challengers" in str(checkpoint) and ".s" not in Path(str(checkpoint)).name:
            got = {**got, "d1": entry(140)}                            # the end: moved
        return got
    w.probe = probe
    w.verdicts = [True]
    st = start_second(home, monkeypatch, w)
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert w.trained == [1000, 2000, 4000] and len(w.judged) == 1
    assert run["status"] == "probation" and "d1" in run["closed"]


def test_not_moved_at_the_end_ends_the_run_as_too_small_a_gradient(home, monkeypatch):
    w = StagedWorld(champ_probe)
    st = start_second(home, monkeypatch, w)
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert w.trained == [1000, 2000, 4000] and not w.judged
    assert run["status"] == "blocked" and "primalý gradient" in run["outcome"]
