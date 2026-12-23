"""E1 step 3: the core's own tasks go through the external checker; reserved items and copies never count."""

import random

import nova.generate as G
from evo.learning import logic2, selfwrite, skills


def test_the_diagnostic_sample_never_touches_the_reserved_items():
    diag = {it["prompt"] for it in selfwrite.diagnostic_items("chain", 600)}
    assert not diag & {it["prompt"] for it in skills.exam_items("chain", 400)}


def test_only_checked_tasks_are_kept_with_their_origin(monkeypatch, tmp_path):
    outs_l = (["Ak lampa A svieti, lampa B svieti. Lampa A svieti. Svieti lampa B?",       # good
                 "Ak lampa A svieti, lampa B svieti. Lampa A svieti. Svieti lampa B?",       # a repeat
                 "lampa lampa svieti svieti",                                              # nonsense
                 "If lamp C is on, lamp D is off. Lamp D is on. Is lamp C on?"])
    langs = {"sk": iter([o for o in outs_l if not o.startswith("If")] * 5), "en": iter([o for o in outs_l if o.startswith("If")] * 9)}

    def gen(m, t, prompt, lang, *a, **k):          # like the real one: the prompt (ending with the start) + the rest
        assert prompt.endswith(selfwrite.START[lang]) and ("Odpoveď:" in prompt or "Answer:" in prompt)
        out = next(langs[lang])
        return prompt + out[len(selfwrite.START[lang].strip()):] + "\nÚloha: ..."
    monkeypatch.setattr(G, "generate", gen)
    wrong = [logic2.chain(random.Random(s), "sk" if s % 2 else "en") | {"seed": s} for s in range(6)]
    r = selfwrite.write(None, None, wrong, n=2, max_tries=10)
    assert len(r["kept"]) == 2 and r["tries"] >= 3
    assert {c["answer"] for c in r["kept"]} == {"yes", "no"}
    assert all(c["author"] == "core" and "help" in c for c in r["kept"])
    assert any(not x["accepted"] for x in r["log"])
    p = selfwrite.to_material(r["kept"], tmp_path)
    assert p.read_text().count("\n") == 2


def test_no_answer_takes_more_than_two_fifths_of_the_own_tasks(monkeypatch):
    """22.10: 62 % of the core's first 600 tasks asked about an unrelated lamp ("cannot tell") - easy practice."""
    import itertools
    pairs = itertools.cycle([(a, b) for a in "ABCDEFGH" for b in "JKLMNOPR" if a != b])
    n = itertools.count()

    def gen(m, t, prompt, lang, *a, **k):
        x, y = next(pairs)
        task = (f"Ak lampa {x} svieti, lampa {y} svieti. Lampa {x} svieti. Svieti lampa {y}?" if next(n) % 4 == 0
                else f"Ak lampa {x} svieti, lampa {y} svieti. Lampa {y} svieti. Svieti lampa {x}?")   # cannot tell
        return prompt + task[len("Ak lampa"):]
    monkeypatch.setattr(G, "generate", gen)
    wrong = [logic2.chain(random.Random(s), "sk") | {"seed": s} for s in range(4)]
    r = selfwrite.write(None, None, wrong, n=4, max_tries=60)
    answers = [c["answer"] for c in r["kept"]]
    assert len(answers) == 4 and answers.count("open") <= 2 and r["tries"] > 4
