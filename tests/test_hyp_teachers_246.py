"""Patch 246: more local hypothesis teachers; idle card asks every teacher."""
import inspect
import json
from pathlib import Path

from evo.engine import director as D


def test_every_hypothesis_teacher_is_registered_and_enabled():
    reg = json.loads(Path("evo/learning/teachers.json").read_text(encoding="utf-8"))["teachers"]
    for name, timeout in D.HYP_TEACHERS:
        assert name in reg, name
        assert timeout > 0
    local = [n for n, _ in D.HYP_TEACHERS if not reg[n].get("base_url")]
    assert {"Devstral-Small-2-24B", "Qwen3.5-9B", "OxCoder-9B"} <= set(local)
    assert all(reg[n].get("enabled") for n in local)


def test_buffer_target_stays_ten():
    assert D.HYP_BUFFER >= 10


def test_idle_card_asks_all_teachers():
    src = inspect.getsource(D.main)
    assert "teachers=HYP_REMOTE" in src
    assert "waiting_for_hypothesis" in D.IDLE_WHATS
