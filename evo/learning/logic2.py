"""
Logic families 2 and 3 of the rotation (the Creator 16.10, claude/nova-rotacia-logiky-plan.md):

  chain     several if-then rules chained into one inference (2-4 rules, forward, backward/contrapositive, a broken
            chain that leaves the answer open, distracting rules that lead nowhere)
  flaw      a conclusion drawn from rules and facts: is it correct, does it not follow, or does it contradict them?
  conflict  a set of statements where exactly one pair cannot both be true: which pair?

Every task is built as a structure (literals about lamps, rules between them) and rendered to text. The answer is NOT
taken from the generator: an independent solver (`solve`, `consistent`) works it out from the structure alone, and a
task whose structure the solver cannot answer uniquely is thrown away and drawn again. The tests check that the
generator's own intention and the solver agree, and that the solver is right on hand-made cases.

A literal is (lamp, on): ("A", True) = lamp A is on. A rule is (if_literal, then_literal). Facts are literals.
"""

from __future__ import annotations

import itertools
import random

LAMPS = "ABCDEFGHJKLMNP"


# ------------------------------------------------------------------ the independent solver

def closure(facts: list[tuple], rules: list[tuple]) -> set[tuple]:
    """Everything that follows: modus ponens on every rule and on its contrapositive (not-then -> not-if)."""
    known = set(facts)
    imps = list(rules) + [((t[0], not t[1]), (i[0], not i[1])) for i, t in rules]
    changed = True
    while changed:
        changed = False
        for i, t in imps:
            if i in known and t not in known:
                known.add(t)
                changed = True
    return known


def consistent(facts: list[tuple], rules: list[tuple]) -> bool:
    k = closure(facts, rules)
    return not any((lamp, not on) in k for lamp, on in k)


def solve(facts: list[tuple], rules: list[tuple], query: tuple) -> str:
    """'yes' if the query literal follows, 'no' if its opposite follows, 'open' otherwise; 'inconsistent' if the
    premises contradict each other (such a task is never asked)."""
    if not consistent(facts, rules):
        return "inconsistent"
    k = closure(facts, rules)
    if query in k:
        return "yes"
    if (query[0], not query[1]) in k:
        return "no"
    return "open"


# ------------------------------------------------------------------ text

def lit(l: tuple, lang: str) -> str:
    if lang == "sk":
        return f"lampa {l[0]} {'svieti' if l[1] else 'nesvieti'}"
    return f"lamp {l[0]} is {'on' if l[1] else 'off'}"


def rule_text(r: tuple, lang: str) -> str:
    if lang == "sk":
        return f"Ak {lit(r[0], lang)}, {lit(r[1], lang)}."
    return f"If {lit(r[0], lang)}, {lit(r[1], lang)}."


def fact_text(f: tuple, lang: str) -> str:
    s = lit(f, lang)
    return s[0].upper() + s[1:] + "."


def question_text(q: tuple, lang: str) -> str:
    return f"Svieti lampa {q[0]}?" if lang == "sk" else f"Is lamp {q[0]} on?"


ANS = {"sk": {"yes": "áno", "no": "nie", "open": "nedá sa určiť"}, "en": {"yes": "yes", "no": "no", "open": "cannot tell"}}


def _ask(it_answer: str, query: tuple) -> str:
    """The answer to 'is lamp X on?' when the solver says about the literal `query`."""
    if it_answer == "open":
        return "open"
    on = (it_answer == "yes") == query[1]
    return "yes" if on else "no"


def _opts(rng: random.Random, right: str, wrong: list[str]) -> tuple[list[str], int]:
    out = [right] + [w for w in dict.fromkeys(wrong) if w != right]
    out = out[:4]
    rng.shuffle(out)
    return out, out.index(right)


# ------------------------------------------------------------------ family 2: chains of rules

def chain(rng: random.Random, lang: str) -> dict:
    """2-4 rules in a chain; the intent is forward (ponens), backward (tollens through the chain) or broken (open);
    0-2 distracting rules about other lamps. The answer comes from the solver."""
    for _ in range(50):
        k = rng.randint(2, 4)
        lamps = rng.sample(LAMPS, k + 1 + 4)
        path = [(lamps[i], rng.random() < 0.75) for i in range(k + 1)]
        rules = [(path[i], path[i + 1]) for i in range(k)]
        mode = rng.choice(["forward", "backward", "broken"])
        if mode == "forward":
            facts, query = [path[0]], path[-1]
        elif mode == "backward":
            facts, query = [(path[-1][0], not path[-1][1])], path[0]
        else:                                    # the trap: the consequent holds, nothing follows backwards
            facts, query = [path[-1]], path[0]
        n_dis = rng.randint(0, 2)
        others = lamps[k + 1:]
        dis = [((others[2 * j], rng.random() < 0.5), (others[2 * j + 1], rng.random() < 0.5)) for j in range(n_dis)]
        allr = rules + dis
        rng.shuffle(allr)
        verdict = solve(facts, allr, query)
        if verdict == "inconsistent":
            continue
        answer = _ask(verdict, query)
        body = " ".join(rule_text(r, lang) for r in allr) + " " + " ".join(fact_text(f, lang) for f in facts)
        q = body + " " + question_text(query, lang)
        o, i = _opts(rng, ANS[lang][answer], [ANS[lang][x] for x in ("yes", "no", "open")])
        return {"prompt": q, "options": o, "answer": i, "lang": lang,
                "struct": {"facts": facts, "rules": allr, "query": query},
                "feat": {"rules": k, "mode": mode, "distractors": n_dis, "answer": answer}}
    raise RuntimeError("no consistent chain")


# ------------------------------------------------------------------ family 3a: is the conclusion right?

FLAW = {"sk": {"valid": "záver je správny", "nonseq": "záver z toho neplynie", "contra": "záver odporuje podmienkam"},
        "en": {"valid": "the conclusion is right", "nonseq": "the conclusion does not follow", "contra": "the conclusion contradicts the premises"}}


def flaw(rng: random.Random, lang: str) -> dict:
    """Rules and facts, then someone's conclusion about one lamp. Common faulty steps are planted on purpose
    (affirming the consequent, denying the antecedent, a wrong sign at the end of a chain)."""
    for _ in range(50):
        k = rng.randint(1, 3)
        lamps = rng.sample(LAMPS, k + 1)
        path = [(lamps[i], rng.random() < 0.75) for i in range(k + 1)]
        rules = [(path[i], path[i + 1]) for i in range(k)]
        kind = rng.choice(["valid", "nonseq", "sign"])     # each verdict a third of the time (no answer wins by habit)
        if kind == "nonseq":
            kind = rng.choice(["converse", "inverse"])
        if kind == "valid":
            facts, concl = [path[0]], path[-1]
        elif kind == "converse":                 # B holds, so A held - does not follow
            facts, concl = [path[-1]], path[0]
        elif kind == "inverse":                  # A does not hold, so B does not - does not follow
            facts, concl = [(path[0][0], not path[0][1])], (path[-1][0], not path[-1][1])
        else:                                    # the right chain, the wrong sign at the end - contradicts
            facts, concl = [path[0]], (path[-1][0], not path[-1][1])
        v = solve(facts, rules, concl)
        if v == "inconsistent":
            continue
        verdict = {"yes": "valid", "no": "contra", "open": "nonseq"}[v]
        body = " ".join(rule_text(r, lang) for r in rules) + " " + " ".join(fact_text(f, lang) for f in facts)
        said = (f"Niekto z toho usúdil: {lit(concl, lang)}. Je to správne?" if lang == "sk"
                else f"Someone concluded from this: {lit(concl, lang)}. Is that right?")
        o, i = _opts(rng, FLAW[lang][verdict], list(FLAW[lang].values()))
        return {"prompt": body + " " + said, "options": o, "answer": i, "lang": lang,
                "struct": {"facts": facts, "rules": rules, "conclusion": concl},
                "feat": {"rules": k, "planted": kind, "verdict": verdict}}
    raise RuntimeError("no flaw task")


# ------------------------------------------------------------------ family 3b: which statements contradict?

def conflict_pairs(rules: list[tuple], facts: list[tuple]) -> list[tuple[int, int]]:
    """Pairs of numbered facts that cannot both be true under the rules (each fact alone can) - by the solver."""
    if not all(consistent([f], rules) for f in facts):
        return []
    return [(i, j) for i, j in itertools.combinations(range(len(facts)), 2) if not consistent([facts[i], facts[j]], rules)]


def conflict(rng: random.Random, lang: str) -> dict:
    """Rules that always hold, then 4-5 numbered observations; exactly one pair of observations cannot both be true -
    either directly (a lamp on and off) or only through a chain of 1-3 rules. Which pair?"""
    for _ in range(200):
        lamps = rng.sample(LAMPS, 8)
        depth = rng.choice([0, 1, 2, 3])
        path = [(lamps[i], rng.random() < 0.75) for i in range(depth + 1)]
        rules = [(path[i], path[i + 1]) for i in range(depth)]
        for _ in range(rng.randint(0, 2)):                    # rules that lead nowhere
            a, b = rng.sample(lamps[4:], 2)
            rules.append(((a, rng.random() < 0.5), (b, rng.random() < 0.5)))
        facts = [path[0], (path[-1][0], not path[-1][1])]
        n = rng.randint(4, 5)
        while len(facts) < n:
            facts.append((rng.choice(lamps[4:]), rng.random() < 0.5))
        rng.shuffle(facts)
        rng.shuffle(rules)
        pairs = conflict_pairs(rules, facts)
        if len(pairs) != 1 or len(set(facts)) != len(facts):
            continue
        i, j = pairs[0]
        head = ("Vždy platí: " if lang == "sk" else "Always: ") + (" ".join(rule_text(r, lang) for r in rules) if rules else ("nič ďalšie." if lang == "sk" else "nothing else."))
        obs = " ".join(f"({m + 1}) {fact_text(f, lang)}" for m, f in enumerate(facts))
        q = f"{head} {'Pozorovania' if lang == 'sk' else 'Observations'}: {obs} " + (
            "Ktoré dve pozorovania nemôžu platiť naraz?" if lang == "sk" else "Which two observations cannot both be true?")
        def name(p):
            return f"{p[0] + 1} a {p[1] + 1}" if lang == "sk" else f"{p[0] + 1} and {p[1] + 1}"
        wrong = [name(p) for p in itertools.combinations(range(len(facts)), 2) if p != (i, j)]
        rng.shuffle(wrong)
        o, a = _opts(rng, name((i, j)), wrong)
        return {"prompt": q, "options": o, "answer": a, "lang": lang,
                "struct": {"rules": rules, "facts": facts}, "feat": {"observations": n, "depth": depth}}
    raise RuntimeError("no conflict task")


KINDS = {"chain": chain, "flaw": flaw, "conflict": conflict}


# ------------------------------------------------------------------ the checker for tasks the core writes itself (E1)

import re as _re

_LIT_SK = r"lampa ([A-Z]) (svieti|nesvieti)"
_LIT_EN = r"lamp ([A-Z]) is (on|off)"


def _lit(m, lang):
    return (m[0], m[1] in ("svieti", "on"))


def parse_chain(text: str) -> dict | None:
    """A chain task written in the lamp language -> its structure, or None if it is not one well-formed task:
    rules 'Ak lampa X svieti, lampa Y nesvieti.' / 'If lamp X is on, lamp Y is off.', facts 'Lampa X svieti.',
    one question 'Svieti lampa X?' / 'Is lamp X on?'. Nothing else may be in it. The answer is NOT read from the
    text - the solver works it out (`check`)."""
    t = " ".join(text.strip().split())
    for lang, L, rule_re, q_re in (("sk", _LIT_SK, rf"Ak {_LIT_SK}, {_LIT_SK}\.", r"Svieti lampa ([A-Z])\?"),
                                   ("en", _LIT_EN, rf"If {_LIT_EN}, {_LIT_EN}\.", r"Is lamp ([A-Z]) on\?")):
        rules = [((a, b in ("svieti", "on")), (c, d in ("svieti", "on"))) for a, b, c, d in _re.findall(rule_re, t)]
        rest = _re.sub(rule_re, " ", t)
        fact_re = L[0].upper() + L[1:] + r"\."
        facts = [_lit(m, lang) for m in _re.findall(fact_re, rest)]
        rest = _re.sub(fact_re, " ", rest)
        qs = _re.findall(q_re, rest)
        rest = _re.sub(q_re, " ", rest).strip()
        if rules and facts and len(qs) == 1 and not rest:
            return {"lang": lang, "rules": rules, "facts": facts, "query": (qs[0], True)}
    return None


def check(text: str, avoid: set[str] | None = None) -> dict | None:
    """The external check of a task the core wrote: well-formed, the premises consistent, the answer worked out by
    the solver (never taken from the writer), not one of the texts to avoid (reserved exam items, the examples
    shown). Returns the task with its answer, or None."""
    s = parse_chain(text)
    if s is None:
        return None
    norm = " ".join(text.split())
    if avoid and norm in avoid:
        return None
    v = solve(s["facts"], s["rules"], s["query"])
    if v == "inconsistent":
        return None
    lamps_q = s["query"][0]
    if lamps_q not in {l for r in s["rules"] for l in (r[0][0], r[1][0])} | {f[0] for f in s["facts"]}:
        return None                                  # a question about a lamp nothing is said about
    answer = _ask(v, s["query"])
    return {"prompt": norm, "answer_text": ANS[s["lang"]][answer], "answer": answer, "struct": s}


def _render(lang: str, rules: list[tuple], facts: list[tuple], query_lamp: str) -> str:
    def lit(l, cap=False):
        if lang == "sk":
            s = f"lampa {l[0]} {'svieti' if l[1] else 'nesvieti'}"
        else:
            s = f"lamp {l[0]} is {'on' if l[1] else 'off'}"
        return s[0].upper() + s[1:] if cap else s
    parts = [(f"Ak {lit(a)}, {lit(b)}." if lang == "sk" else f"If {lit(a)}, {lit(b)}.") for a, b in rules]
    parts += [lit(f, cap=True) + "." for f in facts]
    parts.append(f"Svieti lampa {query_lamp}?" if lang == "sk" else f"Is lamp {query_lamp} on?")
    return " ".join(parts)


def trivial(c: dict) -> str | None:
    """7.11 (the Creator's check by hand): why a checked task has no thinking in it - a rule about one lamp only, or
    no fact about a lamp of its rules (then the rules play no part). None: it has."""
    st = c["struct"]
    if any(a[0] == b[0] for a, b in st["rules"]):
        return "a rule about one lamp only"
    used = {l for a, b in st["rules"] for l in (a[0], b[0])}
    if not any(f[0] in used for f in st["facts"]):
        return "no fact about a lamp of its rules"
    return None


def repair(text: str) -> dict | None:
    """6.11 (the Creator: "nechaj ho spraviť, nech to zapíše, potom mu to oprav a pošli"): a task the core wrote that
    the check refused, made into a correct task the closest way - the pieces it did write in the lamp language are
    kept, junk between them dropped, a missing or extra question fixed, a fact that makes the premises contradict each
    other dropped, a question about a lamp nothing is said about moved to a lamp of the last rule. Returns the
    corrected task with its answer (worked out by the solver) and the list of what was wrong - or None if nothing in the
    lamp language is there to keep. The repair is outside help (recorded with every pair)."""
    t = " ".join(str(text).strip().split())
    best = None
    for lang, L, rule_re, q_re in (("sk", _LIT_SK, rf"Ak {_LIT_SK}, {_LIT_SK}\.", r"Svieti lampa ([A-Z])\?"),
                                   ("en", _LIT_EN, rf"If {_LIT_EN}, {_LIT_EN}\.", r"Is lamp ([A-Z]) on\?")):
        rules = [((a, b in ("svieti", "on")), (c, d in ("svieti", "on"))) for a, b, c, d in _re.findall(rule_re, t)]
        rest = _re.sub(rule_re, " ", t)
        fact_re = L[0].upper() + L[1:] + r"\."
        facts = [_lit(m, lang) for m in _re.findall(fact_re, rest)]
        rest = _re.sub(fact_re, " ", rest)
        qs = _re.findall(q_re, rest)
        rest = _re.sub(q_re, " ", rest).strip()
        if rules or facts:
            score = len(rules) + len(facts)
            if best is None or score > best[0]:
                best = (score, lang, rules, facts, qs, rest)
    if best is None:
        return None
    _, lang, rules, facts, qs, rest = best
    wrong = []
    if rest:
        wrong.append("text navyše mimo pravidiel, faktov a otázky" if lang == "sk" else "extra text outside rules, facts and the question")
    if any(a[0] == b[0] for a, b in rules):               # 7.11: "if C is off, C is off" says nothing
        rules = [r for r in rules if r[0][0] != r[1][0]]
        wrong.append("pravidlo len o jednej lampe" if lang == "sk" else "a rule about one lamp only")
    if not rules:
        return None                                       # nothing to reason over: not repairable into a chain task
    if not facts:
        facts = [rules[0][0]]
        wrong.append("chýbal fakt" if lang == "sk" else "a fact was missing")
    used = {l for r in rules for l in (r[0][0], r[1][0])}
    if not any(f[0] in used for f in facts):              # 7.11: the facts were about no lamp of the rules
        q0 = qs[0] if qs else None
        r = next((r for r in rules if r[1][0] == q0), rules[0])
        facts = [r[0]]
        wrong.append("fakt o lampe, o ktorej nehovorí žiadne pravidlo" if lang == "sk" else "the fact was about a lamp no rule names")
    dedup = []
    for f in facts:
        if f not in dedup:
            dedup.append(f)
    facts = dedup
    while facts and not consistent(facts, rules):
        facts = facts[:-1]
        wrong.append("fakty si protirečili" if lang == "sk" else "the facts contradicted each other")
    if not facts or not consistent(facts, rules):
        return None
    lamps = {l for r in rules for l in (r[0][0], r[1][0])} | {f[0] for f in facts}
    if len(qs) == 0:
        q = rules[-1][1][0]
        wrong.append("chýbala otázka" if lang == "sk" else "the question was missing")
    else:
        q = qs[0]
        if len(qs) > 1:
            wrong.append("viac otázok naraz" if lang == "sk" else "more than one question")
    if q not in lamps:
        q = rules[-1][1][0]
        wrong.append("otázka o lampe, o ktorej nič nevieme" if lang == "sk" else "a question about a lamp nothing is said about")
    fixed = _render(lang, rules, facts, q)
    c = check(fixed)
    if c is None or trivial(c):
        return None
    c["wrong"] = sorted(set(wrong)) or (["(bez zmeny)"] if lang == "sk" else ["(unchanged)"])
    c["draft"] = t[:300]
    return c
