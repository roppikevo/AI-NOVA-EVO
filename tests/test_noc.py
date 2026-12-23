"""Nočný beh (Tvorca 6.12 20:37): len meranie a slučka bez učenia; príznaky zlepšenia a zhoršenia."""
from pathlib import Path

from evo.engine import noc as N


def test_flags_alarm_and_improvement():
    first = {"triedy": {"d1/forma1": {"jadro": 229, "s_overovacom": 257, "up": 28, "down": 0, "p": 0.0, "n": 300},
                        "d2/forma1": {"jadro": 80, "s_overovacom": 82, "up": 3, "down": 1, "p": 0.3, "n": 150}}}
    same = N.flags(first, [first])
    assert same == []
    bad = {"triedy": {"d1/forma1": {"jadro": 200, "s_overovacom": 201, "up": 2, "down": 1, "p": 0.5, "n": 300}}}
    f = N.flags(bad, [first])
    assert any("nie je významný" in x for x in f) and any("kleslo" in x for x in f)
    good = {"triedy": {"d2/forma1": {"jadro": 80, "s_overovacom": 100, "up": 20, "down": 0, "p": 0.0, "n": 150}}}
    assert any("ZLEPŠENIE" in x and "d2/forma1" in x for x in N.flags(good, [first]))


def test_every_night_has_new_seeds_and_nothing_learns():
    assert N.SEED_BASE >= 11_000_000                      # never z014, battery, block 240, the confirmation set
    src = Path("evo/engine/noc.py").read_text(encoding="utf-8")
    assert "package_train" not in src and ".backward(" not in src and "release(" not in src and "blok240.pt" not in src
