"""6.11: refused tasks the core wrote are repaired and given back (draft -> what was wrong -> corrected task)."""
from evo.learning import logic2, selfwrite


def test_a_task_without_a_question_gets_one_about_a_lamp_it_names():
    c = logic2.repair("If lamp A is on, lamp B is off. Lamp A is on. blah")
    assert c is not None and c["prompt"].endswith("Is lamp B on?") and c["answer"] == "no"
    assert any("question" in w for w in c["wrong"]) and any("extra" in w for w in c["wrong"])


def test_contradicting_facts_are_dropped_and_an_unknown_lamp_is_not_asked():
    c = logic2.repair("Ak lampa A svieti, lampa B svieti. Lampa A svieti. Lampa B nesvieti. Svieti lampa Z?")
    assert c is not None and "Lampa B nesvieti" not in c["prompt"] and c["prompt"].endswith("Svieti lampa B?")
    assert c["answer"] == "yes" and logic2.check(c["prompt"]) is not None


def test_nothing_in_the_lamp_language_is_not_repaired():
    assert logic2.repair("hello world") is None


def test_corrections_give_two_rows_per_repaired_draft_and_skip_accepted_ones():
    log = [{"text": "If lamp A is on, lamp B is on. Lamp A is on.", "accepted": False},
           {"text": "If lamp C is on, lamp D is on. Lamp C is on. Is lamp D on?", "accepted": True}]
    rows = selfwrite.corrections(log, [])
    assert len(rows) == 2 and rows[0]["topic"] == "chain-writing" and rows[0]["text"].startswith("The corrected task:")
    assert rows[1]["text"] == "yes" and "vonkajšia pomoc" in rows[1]["help"]


def test_a_valid_task_refused_only_by_the_quota_is_not_given_back_as_a_correction():
    log = [{"text": "If lamp A is on, lamp B is on. Lamp A is on. Is lamp B on?", "accepted": True, "over_quota": "yes"}]
    assert selfwrite.corrections(log, []) == []
