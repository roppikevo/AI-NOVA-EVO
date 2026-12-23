"""Slučka samoopravy (Tvorca 6.12 20:20): hľadanie začiatku, nie tréning."""
from pathlib import Path

from evo.engine import samooprava as S

IT = {"prompt": "x", "lang": "en", "struct": {"facts": [["P", True], ["G", True], ["H", False], ["A", True]],
                                              "rules": [[["G", True], ["A", False]], [["P", False], ["F", True]]]}}
GOOD = "(2) lamp G is on; by the rule if lamp G is on, lamp A is off, so lamp A is off; (4) lamp A is on - they contradict."


def test_the_own_thinking_first_and_no_search_when_the_overseer_accepts_it():
    calls = []
    r = S.solve(IT, lambda it, pre: calls.append(pre) or GOOD)
    assert r["stav"] == "overovač prijal myslenie jadra" and calls == [""]


def test_starts_in_task_order_and_the_first_that_fits_is_kept():
    calls = []

    def think(it, pre):
        calls.append(pre)
        return GOOD if pre.startswith("(2)") else "(1) lamp P is on; nothing"
    r = S.solve(IT, think)
    assert r["stav"] == "začiatok opravil overovač" and r["zaciatok"] == 2
    assert calls == ["", "(1) lamp P is on;", "(2) lamp G is on;"]


def test_no_start_fits_is_only_counted():
    r = S.solve(IT, lambda it, pre: "(1) lamp P is on; by the rule if lamp P is on, lamp P is on")
    assert r["stav"] == "nesedel žiadny začiatok" and r["toci_sa"]
    s = S.summary([r, {"stav": "overovač prijal myslenie jadra"}])
    assert s["nesedel žiadny začiatok"] == 1 and s["nesedel žiadny - z toho sa točí"] == 1


def test_memory_is_written_and_nothing_learns_or_loads_block_240(tmp_path):
    S.remember(IT, {"stav": "nesedel žiadny začiatok", "zaciatok": None, "toci_sa": False}, tmp_path / "p.jsonl", "t")
    assert '"stav": "nesedel žiadny začiatok"' in (tmp_path / "p.jsonl").read_text()
    src = Path("evo/engine/samooprava.py").read_text(encoding="utf-8")
    assert "blok240" not in src and "package_train" not in src and ".backward(" not in src and "optim" not in src
    assert "solver_pair" not in src and "conflict_path" not in src           # the solver never says the number
