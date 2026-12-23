"""14.11 (the Creator: "áno"): thinking is a way of practising the core can choose itself."""
import json

from evo.engine import initiative, problems
from evo.learning import drive, skills, thinking


def test_think_is_a_way_the_core_can_name_and_the_register_can_explain():
    assert "think" in drive.STRATEGIES and "think" in initiative.CAUSES
    assert problems.hypothesis("think", "skills/conflict/think", None)["prediction"]
    s = drive.STRATEGIES["think"]
    assert s["package"] and s["steps"] <= 4000 and s["think"]


def test_only_kinds_with_a_way_writer_can_be_practised_by_thinking():
    assert drive.can_think_for("skills/conflict/think") and drive.can_think_for("skills/deduction/new")
    assert not drive.can_think_for("skills/arith/new") and not drive.can_think_for("rulelab/deeper")


def test_thinking_rows_have_the_way_in_thinking_and_never_a_reserved_item():
    for kind in thinking.KINDS:
        rows = [json.loads(r) for r in thinking.rows(kind, 30, seed=1)]
        assert len(rows) == 30 and all(r["text"].startswith("<think>") and "</think>" in r["text"] for r in rows)
        exam = {e["prompt"] for e in skills.exam_items(kind, 400)}
        assert not {r["prompt"] for r in rows} & exam


def test_a_chain_is_written_short_one_conclusion_per_step():
    it, way = thinking.chain("t", 3, 4)
    assert way.count(".") == 4 and "každý" not in way.lower() and "every" not in way.lower()
    assert it["options"][it["answer"]]


def test_the_think_material_puts_thinking_rows_in_place_of_the_target_practice(tmp_path):
    out = drive.build_material(["skills/conflict"], "think", root=tmp_path, seed=2)
    rows = [json.loads(r) for r in (out / "material.jsonl").read_text(encoding="utf-8").splitlines()]
    think = [r for r in rows if r.get("source") == "skills-think"]
    plain_conflict = [r for r in rows if r.get("topic") == "conflict" and r.get("source") == "skills"]
    assert len(think) == drive.STRATEGIES["think"]["n_target"] and not plain_conflict
