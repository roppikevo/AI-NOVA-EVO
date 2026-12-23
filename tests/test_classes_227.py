"""Patch 227 (the Creator 26.11 18:47): the projection (A-GEM) - pure depth 1, a memory of depth 0 right answers."""
import json
from pathlib import Path

from evo.engine import classes as K
from evo.engine import director as d
from tests.test_classes_224 import champ_probe, entry
from tests.test_classes_225 import StagedWorld, setup_run
from tests.test_director import fresh, home  # noqa: F401


def test_the_fourth_policy_is_the_projection_only():
    r = K.POLICY_4["recipes"]
    assert len(r) == 1 and r[0]["id"] == "agem" and r[0]["lr"] == "5e-5" and r[0]["steps"] == 1000
    assert r[0]["probe_at"] == [200, 500] and r[0]["neighbour_share"] == 0.0 and r[0]["agem_memory_rows"] == 1000
    assert K.POLICY_4["anchors"] == K.POLICY["anchors"] and K.POLICY_4["keep_on_fall"]
    assert K.fingerprint(K.POLICY_4) not in (K.fingerprint(K.POLICY), K.fingerprint(K.POLICY_2))


def start_fourth(home, monkeypatch):
    setup_run(home, monkeypatch, second=True)
    st = fresh()
    c = d.curriculum_state(st)
    c.update({"run_224_started": "x", "run_225_started": "x"})
    old = K.start_run(st, K.POLICY_2)
    old.update({"status": "blocked", "active": "d1", "blocked": {"why": "kotva"}})
    return st


class AgemWorld(StagedWorld):
    def run(self, cmd, timeout_h, nice=0):
        rc, tail = super().run(cmd, timeout_h, nice)
        if "evo.learning.package_train" in cmd and "--agem-memory" in cmd:
            out = cmd[cmd.index("--out") + 1]
            Path(f"{out}.agem.json").write_text(json.dumps({"steps": self.step, "projected": self.step // 3}))
        return rc, tail


def test_the_projection_runs_with_a_memory_of_right_depth_0_and_keeps_a_fallen_checkpoint(home, monkeypatch):
    monkeypatch.setattr(K, "_rows_like", lambda cls, base, n, seed, wrong=True: (['{"text": "m"}'] * n, {"depth": {"0": n}, "start": {"on": n}}))
    w = AgemWorld(champ_probe)
    orig = w.probe

    def probe(checkpoint, cls, policy=None):
        got = orig(checkpoint, cls, policy)
        return {**got, "d0": entry(140)} if ".s500" in str(checkpoint) else got
    w.probe = probe
    st = start_fourth(home, monkeypatch)
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert run["policy"]["version"] == "224-4"
    cmd = next(c for c in w.cmds if "evo.learning.package_train" in c)
    mem = Path(cmd[cmd.index("--agem-memory") + 1]) / "material.jsonl"
    assert len(mem.read_text().splitlines()) == 1000 and cmd[cmd.index("--agem-batch") + 1] == "8"
    assert w.trained == [200, 500] and not w.judged
    assert run["status"] == "blocked" and "obchádzka (226)" in run["outcome"]
    kept = list(Path("evo/director/kept").glob("*-s500.pt"))
    assert len(kept) == 1


def test_no_move_names_the_projection(home, monkeypatch):
    monkeypatch.setattr(K, "_rows_like", lambda cls, base, n, seed, wrong=True: (['{"text": "m"}'] * n, {"depth": {"0": n}, "start": {"on": n}}))
    w = AgemWorld(champ_probe)
    st = start_fourth(home, monkeypatch)
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert w.trained == [200, 500, 1000] and "projekcia zasahuje (orezaných 333 z 1000 krokov)" in run["outcome"]
    assert Path("evo/director/kept/self_class-d1-agem-1.pt").exists()      # kept though nothing fell
