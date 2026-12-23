"""Patch 228 (the Creator 27.11 14:42): the conclusion of the thinking beside the probe - what it names itself
(explicit) and what the meter builds from its facts (derived), right only if the solver says so. Reported only."""
from evo.engine import classes as K


def test_the_explicit_pair_is_what_the_thinking_names_and_the_derived_one_is_built():
    assert K.explicit_pair("(2) lampa L nesvieti; (4) lampa P nesvieti - to si protirečí.") == (2, 4)
    assert K.explicit_pair("(1) A; (3) B - rozpor: 3 a 1.") == (1, 3)
    assert K.explicit_pair("(2) lampa L nesvieti; podľa pravidla") is None              # no closing sentence
    it = next(i for i in K.pool("d0"))
    obs = K._OBS_RX.findall(it["prompt"])
    a, b = [int(n) for n, _ in obs[:2]]
    t = f"(9) {obs[0][1]} ; (8) {obs[1][1]} - to si protirečí."
    assert K.derived_pair(it, t) == (a, b) and K.explicit_pair(t) == (8, 9)


def test_a_pair_is_right_only_by_the_solver_and_the_columns_count_it():
    items = K.pool("d0")[:20]
    right = []
    for it in items:
        facts = it["struct"]["facts"]
        right.append(next((i + 1, j + 1) for i in range(len(facts)) for j in range(i + 1, len(facts)) if facts[i][0] == facts[j][0]))
    assert all(K.pair_right(it, p) for it, p in zip(items, right))
    thoughts = [f"({p[0]}) x; ({p[1]}) y - to si protirečí." for p in right]
    c = K.conclusion_columns(items, thoughts)
    assert c["zaver_vyslovny"] == 1.0 and c["zaver_odvodeny"] == 0.0 and len(c["correct_vyslovny"]) == 20


def test_the_columns_are_reported_beside_the_probe_and_decide_nothing():
    base = {"d1": {"correct": "1" * 100 + "0" * 55, "n": 155, "zaver_vyslovny": 0.3, "zaver_odvodeny": 0.5}}
    now = {"d1": {"correct": "1" * 100 + "0" * 55, "n": 155, "zaver_vyslovny": 0.9, "zaver_odvodeny": 0.9}}
    r = K.decide(base, now, "d1", K.POLICY)
    assert r["columns"]["d1"]["zaver_vyslovny"] == [0.3, 0.9] and not r["moved"] and not r["judge"]
