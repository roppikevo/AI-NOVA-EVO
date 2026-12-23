"""The Creator 23.10 (audit of the judge): a change confined to the items of one right answer is a shift of the core's
preference, not a skill gained or lost - it counts neither way; a real change across the answers still counts."""

import random

from evo.engine import abilities as A

M = "skills/logic-if/form"


def classes(n=200):
    return A.answer_classes(M, n)


def test_the_right_answers_are_made_again_from_the_items():
    c = classes()
    assert len(c) == 200 and set(c) == {"yes", "no", "cannot tell"}
    r = A.answer_classes("rulelab/deeper", 200)
    assert "cannot tell" in r and "a person" in r
    f = A.answer_classes("skills/flaw/new", 200)
    assert set(f) == {"valid", "does not follow", "contradicts"}
    assert A.answer_classes("something/else", 10) is None


def _flip(base, cls, which, to):
    return "".join(to if c == which else x for x, c in zip(base, cls))


def test_logic_if_form_like_on_23_10_a_flip_of_cannot_tell_is_no_loss_either_way():
    c = classes()
    # what every core does: "yes" always right, "no" never, "cannot tell" all right (v4) or all wrong (challengers)
    champ = "".join("1" if k in ("yes", "cannot tell") else "0" for k in c)
    chall = _flip(champ, c, "cannot tell", "0")
    cmp = A.compare({M: {"accuracy": champ.count("1") / 200, "correct": champ}},
                    {M: {"accuracy": chall.count("1") / 200, "correct": chall}})
    assert cmp["worse"] == [] and cmp["better"] == []
    s = cmp["preference_shift"][M]
    assert s["answer"] == "cannot tell" and s["direction"] == "worse" and s["changed"] == c.count("cannot tell")
    back = A.compare({M: {"accuracy": 0, "correct": chall}}, {M: {"accuracy": 0, "correct": champ}})
    assert back["better"] == [] and back["preference_shift"][M]["direction"] == "better"      # no champion on a flip


def test_a_real_loss_across_the_answers_still_counts():
    c = classes()
    rng = random.Random(1)
    champ = "".join("1" if rng.random() < 0.85 else "0" for _ in c)
    chall = list(champ)
    for i, k in enumerate(c):                       # lose a third of the right ones in every answer class
        if champ[i] == "1" and rng.random() < 0.35:
            chall[i] = "0"
    chall = "".join(chall)
    cmp = A.compare({M: {"accuracy": 0, "correct": champ}}, {M: {"accuracy": 0, "correct": chall}})
    assert cmp["worse"] == [M] and M not in cmp["preference_shift"]


def test_a_loss_mostly_in_one_class_but_also_elsewhere_still_counts():
    c = classes()
    champ = "1" * 200
    chall = list(_flip(champ, c, "cannot tell", "0"))
    lost = 0
    for i, k in enumerate(c):                       # and 12 more lost among the other answers
        if k != "cannot tell" and lost < 12:
            chall[i] = "0"
            lost += 1
    cmp = A.compare({M: {"accuracy": 1, "correct": champ}}, {M: {"accuracy": 0, "correct": "".join(chall)}})
    assert cmp["worse"] == [M]


def test_an_answer_never_given_right_marks_the_skill_as_not_learned():
    c = classes()
    row = {"accuracy": 0.62, "chance": 0.333, "correct": "".join("0" if k == "no" else "1" for k in c)}
    assert A.never_right(M, row) == ["no"]
    rows = [{"name": "X", "role": "champion", "board": {M: row}}]
    d = A.deficits(rows, "X")
    assert d and d[0]["never_right"] == ["no"] and d[0]["not_learned"]
    assert any("NENAUČENÉ" in line for line in A.text(rows, "X"))


def test_only_logical_answers_are_reported_as_never_given():
    """A thing never named right in recall (lopta, pero) is not 'a skill not learned' - only yes / no / cannot tell."""
    m = "skills/recall/form"
    c = A.answer_classes(m, 200)
    assert A.never_right(m, {"correct": "0" * len(c)}) == []
