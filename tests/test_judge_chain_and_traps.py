"""The Creator 14.11 19:13: (a) chains of syllogisms after thinking, (b) a preference shift whose traps hold counts."""

from evo.engine import abilities as A
from evo.engine import director as d
from evo.engine import problems as P
from evo.learning import thinking


def test_chain_think_items_half_longer_than_practised_and_never_material():
    items = A.chain_think_items(500)
    depths = [it["feat"]["depth"] for it in items]
    assert set(depths) == {2, 3, 4, 5, 6} and sum(k >= 5 for k in depths) == 250
    assert [it["prompt"] for it in A.chain_think_items(20)] == [it["prompt"] for it in items[:20]]
    rep = {it["prompt"] for it in A.chain_think_items(500, "replicate")}
    assert not rep & {it["prompt"] for it in items}
    mat = {__import__("json").loads(r)["prompt"] for r in thinking.rows("deduction", 3000)}
    assert not mat & ({it["prompt"] for it in items} | rep)
    assert {it["feat"]["rule"] for it in items} == {"all-then", "none", "converse-trap"}
    rec = [__import__("json").loads(r) for r in thinking.chain_rows(60)]
    assert len(rec) == 180 and not {r["prompt"] for r in rec} & thinking.judge_chains()
    assert all("<think>" in r["text"] and r["topic"] == "deduction-chain" for r in rec)
    cls = A.answer_classes(A.THINK_CHAIN, 30)
    assert len(cls) == 30 and "cannot tell" in cls


def test_chain_think_is_a_judged_metric_with_a_recipe():
    assert A.THINK_CHAIN in A.THINK_METRICS and A.kind_of(A.THINK_CHAIN) == "frontier"
    assert "reťaze" in P.describe(A.THINK_CHAIN)
    r = d.RECIPES["think-chain"]
    assert r["trainer"] == "package" and r["needs_material"] and r["material"] == "data/recipes/think_chain" and r["steps"] == 4000


def _boards(trap_after):
    # 40 "no" items 0 -> 1 on 30 of them; 30 traps ("no" is a wrong option); 30 others unchanged
    cls = ["no"] * 40 + ["cannot tell"] * 30 + ["yes"] * 30
    wrong = [{"yes"}] * 40 + [{"no", "yes"}] * 30 + [{"cannot tell"}] * 30
    a = "0" * 40 + "1" * 30 + "10" * 15
    b = "1" * 30 + "0" * 10 + trap_after + "10" * 15
    return ({"m": {"accuracy": a.count("1") / 100, "correct": a}}, {"m": {"accuracy": b.count("1") / 100, "correct": b}},
            lambda k, n, s: cls, lambda k, n, s: wrong)


def test_a_shift_whose_traps_hold_counts_as_better():
    before, after, cls, wrong = _boards("1" * 30)
    out = A.compare(before, after, classes=cls, wrong=wrong)
    assert out["better"] == ["m"] and out["preference_shift"]["m"]["counted"]
    assert out["preference_shift"]["m"]["traps"] == {"items": 30, "lost": 0, "gained": 0, "before": 30, "after": 30,
                                                     "worse_p_one_sided": 0.5, "hold": True}


def test_traps_hold_unless_significantly_worse():
    """The Creator 15.11 ("súhlasím"): attempt 1060 (think-chain) - chains after thinking 0.69 -> 0.974, its 162 traps
    162 -> 161; one trap lost is no sign of saying "no" blindly. Attempt 1063: 8 lost - that one is."""
    w = [{"no"}] * 162
    one = A.traps_hold("1" * 162, "1" * 161 + "0", w, "no")
    assert one["hold"] and one["lost"] == 1 and one["worse_p_one_sided"] == 0.5
    eight = A.traps_hold("1" * 162, "1" * 154 + "0" * 8, w, "no")
    assert not eight["hold"] and eight["worse_p_one_sided"] < 0.01


def test_a_shift_whose_traps_fall_is_only_recorded():
    before, after, cls, wrong = _boards("0" * 5 + "1" * 25)
    out = A.compare(before, after, classes=cls, wrong=wrong)
    assert out["better"] == [] and out["worse"] == [] and "counted" not in out["preference_shift"]["m"]
    assert out["preference_shift"]["m"]["traps"]["hold"] is False


def test_too_few_traps_or_a_shift_down_is_not_counted():
    before, after, cls, wrong = _boards("1" * 30)
    few = lambda k, n, s: [{"yes"}] * 85 + [{"no"}] * 15
    out = A.compare(before, after, classes=cls, wrong=few)
    assert out["better"] == [] and "traps" not in out["preference_shift"]["m"]
    down = A.compare(after, before, classes=cls, wrong=wrong)
    assert down["worse"] == [] and down["better"] == [] and "counted" not in down["preference_shift"]["m"]


def test_option_classes_of_deduction_name_the_wrong_answers():
    w = A.option_classes("skills/deduction/new", 30)
    c = A.answer_classes("skills/deduction/new", 30)
    assert len(w) == 30 and all(x not in ws for x, ws in zip(c, w))
    assert any("no" in ws and x == "cannot tell" for x, ws in zip(c, w))     # the converse trap


def test_the_trap_mix_recipe_has_twice_the_traps_and_its_own_family():
    rows = [__import__("json").loads(r) for r in thinking.chain_rows_mixed({"all-then": 30, "none": 30, "converse-trap": 60})]
    assert len(rows) == 120 and not {r["prompt"] for r in rows} & thinking.judge_chains()
    traps = sum(r["text"].endswith(("nedá sa určiť", "cannot tell")) for r in rows)
    assert traps == 60
    r = d.RECIPES["think-chain-traps"]
    assert r["material"] == "data/recipes/think_chain_traps" and r["steps"] == 4000 and r["needs_material"]
    assert d._family("think-chain-traps") != d._family("hyp:think-chain~steps2700")
