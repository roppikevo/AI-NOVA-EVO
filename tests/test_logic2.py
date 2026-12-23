"""Logic families 2 and 3: the answers come from an independent solver; the solver is checked on hand-made cases and
against the generators' own intention."""

import random

from evo.learning import logic2 as L

A, B, C = ("A", True), ("B", True), ("C", True)
nA, nB, nC = ("A", False), ("B", False), ("C", False)


def test_the_solver_on_hand_made_cases():
    assert L.solve([A], [(A, B), (B, C)], C) == "yes"                 # ponens through a chain
    assert L.solve([nC], [(A, B), (B, C)], A) == "no"                 # tollens through a chain
    assert L.solve([C], [(A, B), (B, C)], A) == "open"                # affirming the consequent: nothing follows
    assert L.solve([nA], [(A, B)], B) == "open"                       # denying the antecedent: nothing follows
    assert L.solve([A, nB], [(A, B)], C) == "inconsistent"
    assert L.consistent([A], [(A, nB)]) and not L.consistent([A, B], [(A, nB)])


def _intent_chain(it):
    s, f = it["struct"], it["feat"]
    path_end_on = s["query"][1]
    if f["mode"] == "forward":
        return "yes" if path_end_on else "no"
    if f["mode"] == "backward":
        return "no" if path_end_on else "yes"
    return "open"


def test_chains_agree_with_their_intention_and_are_answered_by_the_solver():
    for seed in range(400):
        rng = random.Random(seed)
        it = L.chain(rng, "sk" if seed % 2 else "en")
        s = it["struct"]
        assert it["feat"]["answer"] == _intent_chain(it)
        assert L._ask(L.solve(s["facts"], s["rules"], s["query"]), s["query"]) == it["feat"]["answer"]
        assert len(set(it["options"])) == len(it["options"]) == 3


def test_planted_flaws_get_the_verdict_logic_gives_them():
    want = {"valid": "valid", "converse": "nonseq", "inverse": "nonseq", "sign": "contra"}
    seen = set()
    for seed in range(400):
        it = L.flaw(random.Random(seed), "sk" if seed % 2 else "en")
        assert it["feat"]["verdict"] == want[it["feat"]["planted"]]
        seen.add(it["feat"]["planted"])
        lang = "sk" if seed % 2 else "en"
        assert it["options"][it["answer"]] == L.FLAW[lang][it["feat"]["verdict"]]
    assert seen == set(want)


def test_exactly_one_pair_of_observations_clashes_and_it_is_the_answer():
    for seed in range(300):
        lang = "sk" if seed % 2 else "en"
        it = L.conflict(random.Random(seed), lang)
        s = it["struct"]
        pairs = L.conflict_pairs(s["rules"], s["facts"])
        assert len(pairs) == 1
        i, j = pairs[0]
        assert it["options"][it["answer"]] == (f"{i + 1} a {j + 1}" if lang == "sk" else f"{i + 1} and {j + 1}")
        assert not L.consistent([s["facts"][i], s["facts"][j]], s["rules"])


def test_the_same_seed_gives_the_same_task():
    for k, g in L.KINDS.items():
        assert g(random.Random(7), "sk")["prompt"] == g(random.Random(7), "sk")["prompt"]


def test_the_checker_reads_the_generators_own_chains_and_agrees_with_it():
    for seed in range(300):
        it = L.chain(random.Random(seed), "sk" if seed % 2 else "en")
        c = L.check(it["prompt"])
        assert c is not None, it["prompt"]
        assert c["answer"] == it["feat"]["answer"]


def test_the_checker_refuses_broken_ambiguous_or_forbidden_tasks():
    good = "Ak lampa A svieti, lampa B svieti. Lampa A svieti. Svieti lampa B?"
    assert L.check(good)["answer"] == "yes"
    assert L.check("Ak lampa A svieti, lampa B svieti. Lampa A svieti. Svieti lampa B? Áno.") is None   # extra text
    assert L.check("Ak lampa A svieti lampa B svieti. Lampa A svieti. Svieti lampa B?") is None         # malformed
    assert L.check("Ak lampa A svieti, lampa B svieti. Lampa A svieti. Lampa B nesvieti. Svieti lampa B?") is None  # contradiction
    assert L.check("Ak lampa A svieti, lampa B svieti. Lampa A svieti. Svieti lampa Z?") is None        # unrelated lamp
    assert L.check(good, avoid={good}) is None                                                         # a forbidden text
    assert L.check("If lamp A is on, lamp B is off. Lamp B is on. Is lamp A on?")["answer"] == "no"
