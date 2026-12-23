"""19.11: every training replays a little thinking, never one of the judge's items."""
import json

from evo.engine import abilities as A
from evo.learning import drive, thinking


def test_the_thinking_replay_holds_all_three_ways_and_none_of_the_judges_items():
    rows = [json.loads(r) for r in thinking.replay_rows(80)]
    assert len(rows) == 240 and all("<think>" in r["text"] for r in rows)
    topics = {r["topic"] for r in rows}
    assert {"conflict", "deduction", "deduction-chain"} <= topics
    judge = {it["prompt"] for m in A.THINK_METRICS for s in A.THINK_STARTS for it in A.THINK_ITEMS[m](A.THINK_N, s)}
    assert not {r["prompt"] for r in rows} & judge


def test_a_drive_material_carries_the_thinking_replay(tmp_path):
    m = drive.build_material(["skills/ordering"], "practice", tmp_path, seed=3)
    rows = [json.loads(r) for r in (m / "material.jsonl").read_text(encoding="utf-8").splitlines()]
    assert m.name.endswith("-tr2") and sum("<think>" in r.get("text", "") for r in rows) >= 200
    assert any(r.get("topic") == "deduction-chain" for r in rows) and not any(r.get("topic") == "deduction" for r in rows)
