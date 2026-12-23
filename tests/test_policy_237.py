"""Patch 237 (the Creator 30.11 20:14): the package on one S block, chosen by a rule sealed before the measurement."""
from pathlib import Path

from evo.engine import classes as K
from evo.engine import director as d


def sl(drops):
    base = {"d1/forma0": 108, "d1/forma1": 103, "d0/forma0": 175, "d0/forma1": 168}
    h = {"v61": base}
    for i, (a, b) in drops.items():
        h[f"bez_citania_{i}"] = {**base, "d1/forma0": 108 - a, "d1/forma1": 103 - b}
    return {"S": [1, 3, 5, 7], "hybrid": h}


def test_the_rule_needs_a_drop_in_both_forms():
    assert K.choose_s_block(sl({1: (20, 2), 3: (3, 30), 5: (7, 7), 7: (0, 0)}))[0] is None
    assert K.choose_s_block(sl({1: (20, 9), 3: (12, 12), 5: (8, 8), 7: (0, 0)}))[0] == 3
    assert K.choose_s_block(sl({1: (10, 10), 3: (0, 0), 5: (0, 0), 7: (10, 10)}))[0] == 7     # a tie: the later
    assert K.choose_s_block({"S": [1], "hybrid": {"v61": {}}})[0] is None                      # no numbers, no run


def test_only_the_block_changes_against_235():
    a, b = K.POLICY_6, K.policy_237(7)
    ra, rb = a["recipes"][0], b["recipes"][0]
    assert rb["blocks"] == [7] and "last_blocks" not in rb and "forms" not in rb
    assert {k: v for k, v in rb.items() if k not in ("id", "blocks")} == \
        {k: v for k, v in ra.items() if k not in ("id", "last_blocks")}
    assert b["lamp_gate"] == a["lamp_gate"] and b["decide_by"] == "lamps" and b["material_avoids_lamp_sets"]
    assert b["version"] == "237-1" and K.fingerprint(b) != K.fingerprint(K.policy_237(5))


def test_the_trainer_gets_the_block_and_not_the_last_one():
    cmd = d.package_command({"material": "m", "steps": 10, "blocks": [7]}, "i", Path("o"), 1)
    assert cmd[cmd.index("--blocks") + 1] == "7" and "--last-blocks" not in cmd
    src = Path("evo/learning/package_train.py").read_text(encoding="utf-8")
    assert "--blocks and --last-blocks together" in src
