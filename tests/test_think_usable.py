from evo.engine import problems


def _p(metric, tried, status="open"):
    return {"metric": metric, "status": status, "tried": list(tried), "history": [], "failed_hypotheses": [],
            "worked": [], "reopened": [], "best": 0.5}


def test_think_usable_only_with_a_way_writer():
    assert problems.usable("think", "skills/deduction/new")
    assert problems.usable("think", "skills/conflict/think")
    assert not problems.usable("think", "skills/arith/new")
    assert not problems.usable("think", "rulelab/phrasing")
    assert problems.usable("practice", "skills/arith/new")


def test_park_ignores_think_where_it_cannot_practise():
    p = _p("skills/arith/new", ["practice", "longer"])
    assert problems.park_if_exhausted(p, ["practice", "longer", "think"], "c", "d")
    q = _p("skills/deduction/new", ["practice", "longer"])
    assert not problems.park_if_exhausted(q, ["practice", "longer", "think"], "c", "d")


def test_choose_skips_think_where_it_cannot_practise():
    reg = {"problems": {"skills/arith/new": _p("skills/arith/new", ["practice"])}}
    d = [{"metric": "skills/arith/new"}]
    assert problems.choose(reg, d, ["practice", "think"], ["think", "practice"]) is None
    reg["problems"]["skills/deduction/new"] = _p("skills/deduction/new", ["practice"])
    d.append({"metric": "skills/deduction/new"})
    assert problems.choose(reg, d, ["practice", "think"], ["think", "practice"]) == ("skills/deduction/new", "think")
