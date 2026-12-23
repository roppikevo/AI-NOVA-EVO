"""Patch 226 (the Creator 26.11 18:47/18:51): the detour after the projection - v61's trunk frozen, a zero-start
package on the last block (rank 4, once 16), pure depth 1, probed at 200, 500 and 1000 steps."""
from pathlib import Path

from evo.engine import classes as K
from evo.engine import director as d
from tests.test_classes_224 import champ_probe, entry
from tests.test_classes_225 import StagedWorld, setup_run
from tests.test_director import fresh, home  # noqa: F401


def test_the_detours_are_rank_4_then_once_16_and_nothing_else():
    for p, rank in ((K.POLICY_3, 4), (K.POLICY_5, 16)):
        r = p["recipes"]
        assert len(r) == 1 and r[0]["rank"] == rank and r[0]["last_blocks"] == 1 and r[0]["lr"] == "5e-5"
        assert r[0]["steps"] == 1000 and r[0]["probe_at"] == [200, 500] and r[0]["neighbour_share"] == 0.0
        assert p["anchors"] == K.POLICY["anchors"] and p["keep_on_fall"]
    assert "primalá" in K.POLICY_3["outcome_text"]["no_move"] and "vedľa nuly" in K.POLICY_3["outcome_text"]["neighbour_fell"]
    assert "primalá" not in K.POLICY_3["outcome_text"]["neighbour_fell"]


def start_after(home, monkeypatch, policy):
    setup_run(home, monkeypatch, second=True)
    st = fresh()
    c = d.curriculum_state(st)
    c.update({"run_224_started": "x", "run_225_started": "x", "run_227_started": "x"})
    old = K.start_run(st, policy)
    old.update({"status": "blocked", "active": "d1", "blocked": {"why": "x"}})
    return st


def test_after_the_projection_failed_the_detour_trains_the_last_block_and_ends_when_depth_0_falls(home, monkeypatch):
    w = StagedWorld(champ_probe)
    orig = w.probe
    w.probe = lambda ck, cls, policy=None: {**orig(ck, cls, policy), "d0": entry(140)} if ".s200" in str(ck) else orig(ck, cls, policy)
    st = start_after(home, monkeypatch, K.POLICY_4)
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert run["policy"]["version"] == "224-3"
    cmd = next(c for c in w.cmds if "evo.learning.package_train" in c)
    assert cmd[cmd.index("--last-blocks") + 1] == "1" and cmd[cmd.index("--rank") + 1] == "4" and "--agem-memory" not in cmd
    assert w.trained == [200] and not w.judged and "vedľa nuly" in run["outcome"]
    assert list(Path("evo/director/kept").glob("*-s200.pt"))
    d.cycle(st, w)
    assert st["curriculum"]["run"]["policy"]["version"] == "224-3"         # a fall of depth 0: no rank 16


def test_held_but_not_moved_raises_the_rank_once_to_16_then_ends(home, monkeypatch):
    w = StagedWorld(champ_probe)
    st = start_after(home, monkeypatch, K.POLICY_4)
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert run["policy"]["version"] == "224-3" and "hodnosť 4 je primalá" in run["outcome"]
    d.cycle(st, w)
    run = st["curriculum"]["run"]
    assert run["policy"]["version"] == "224-5" and "ani s hodnosťou 16" in run["outcome"]
    cmds = [c for c in w.cmds if "evo.learning.package_train" in c]
    assert cmds[-1][cmds[-1].index("--rank") + 1] == "16"
    assert d.cycle(st, w) == "run_blocked"                                 # and nothing after it
