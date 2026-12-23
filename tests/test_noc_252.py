from pathlib import Path


def test_noc_has_history_and_validation_layers():
    s = Path("evo/engine/noc.py").read_text(encoding="utf-8")
    assert "H.seen_items()" in s and "H.guard_set(" in s and "H.register_set(" in s and "H.log_run(" in s
    assert "V.check(tool, vit, V.gold, V.broken)" in s
    assert "počty neplatia, beh sa neopakuje" in s
    assert s.index("V.check(") < s.index("res = [S.solve(it, think) for it in items]")


def test_fresh_set_has_no_duplicates_254():
    s = Path("evo/engine/noc.py").read_text(encoding="utf-8")
    assert 'it["prompt"] not in taken' in s and "taken.add(" in s
