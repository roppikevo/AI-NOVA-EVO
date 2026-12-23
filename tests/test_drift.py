"""12.11 (the Creator: "áno, schvaľujem"): an ability may not slide further below the best champion since 5.11."""
from evo.engine import abilities as A

K = "rulelab/phrasing"


def _b(acc, n=200):
    k = int(acc * n)
    return {K: {"accuracy": k / n, "chance": 0.33, "correct": "1" * k + "0" * (n - k)}}


def _row(name, board, date="2026-11-10 10:00", role="champion"):
    return {"name": name, "date": date, "role": role, "board": board}


def test_a_challenger_deeper_below_the_best_counts_as_worse():
    rows = [_row("v50", _b(0.76)), _row("v55", _b(0.66))]
    got = A.drift(rows, _b(0.66), _b(0.60))
    assert [d["metric"] for d in got] == [K] and got[0]["best_by"] == "v50"


def test_holding_or_mending_a_slide_is_allowed():
    rows = [_row("v50", _b(0.76)), _row("v55", _b(0.60))]
    assert A.drift(rows, _b(0.60), _b(0.60)) == []
    assert A.drift(rows, _b(0.60), _b(0.62)) == []


def test_a_small_difference_from_the_best_is_not_a_slide():
    rows = [_row("v50", _b(0.70)), _row("v55", _b(0.69))]
    assert A.drift(rows, _b(0.69), _b(0.68)) == []


def test_boards_before_the_scoring_change_and_other_roles_do_not_count():
    rows = [_row("v30", _b(0.90), date="2026-10-27 13:17"), _row("x", _b(0.90), role="challenger"), _row("v55", _b(0.60))]
    assert A.drift(rows, _b(0.60), _b(0.59)) == []          # vs v30 or the challenger: a slide; vs v55: none
