"""
Thinking material: tasks whose answer is preceded by the solver's way, written in the core's thinking
(<think> way </think> answer). 11.-14.11 (the Creator: "premýšľanie je podľa mňa dobrý nápad a cesta k zlepšeniu"):
  H-T1/v56   conflict, the way along the rules          conflict after thinking 0.25 -> 0.44 (judge: v56)
  H-T2/v57   deduction, one step                        deduction after thinking 0.58 -> 0.96 (judge: v57)
  H-T8       chains of 2-4 syllogisms, written SHORT     a chain of 5, never practised, 0.64 -> 0.99
             (only what follows at each step - writing the whole rule out again made the core lose its way)
The core picks this way of practising itself (drive strategy "think", evo.engine.initiative CAUSES). The way is the
solver's (outside help, recorded in every row); the answer is checked by construction.
"""

from __future__ import annotations

import json
import random

from evo.learning import logic2, skills

KINDS = ("conflict", "deduction")          # the kinds with a way-writer


def conflict_path(it: dict):
    """(a, b, path): observation a, along the rules `path`, reaches the lamp observation b contradicts; None if none."""
    rules, facts = it["struct"]["rules"], it["struct"]["facts"]
    pairs = logic2.conflict_pairs(rules, facts)
    if not pairs:
        return None
    for a, b in (pairs[0], pairs[0][::-1]):
        lit, path, seen = tuple(facts[a]), [], {tuple(facts[a])}
        while (lit[0], not lit[1]) != tuple(facts[b]):
            nxt = next((r for r in rules if tuple(r[0]) == lit and tuple(r[1]) not in seen), None)
            if nxt is None:
                path = None
                break
            path.append(nxt)
            lit = tuple(nxt[1])
            seen.add(lit)
        if path is not None:
            return a, b, path
    return None


def conflict_way_short(it: dict) -> str | None:
    """Patch 209: the SHORT way - only what follows at each step (as the chains', H-T8). The full way of a depth-3 item
    is 92 tokens (median), the judge lets the core think 80: it was cut off before the contradiction every time."""
    got = conflict_path(it)
    if got is None:
        return None
    a, b, path = got
    facts, lang = it["struct"]["facts"], it["lang"]
    lt = lambda f: logic2.lit(tuple(f), lang)
    sk = lang == "sk"
    steps = "; ".join([f"({a + 1}) {lt(facts[a])}"] + [lt(r[1]) for r in path])
    x, y = sorted((a + 1, b + 1))
    return f"{steps}; ({b + 1}) {lt(facts[b])} - " + (f"rozpor: {x} a {y}." if sk else f"contradiction: {x} and {y}.")


def conflict_way(it: dict) -> str | None:
    """From one observation along the rules to the lamp the other observation contradicts (H-T1)."""
    rules, facts = it["struct"]["rules"], it["struct"]["facts"]
    lang = it["lang"]
    pairs = logic2.conflict_pairs(rules, facts)
    if not pairs:
        return None
    for a, b in (pairs[0], pairs[0][::-1]):
        lit, path, seen = tuple(facts[a]), [], {tuple(facts[a])}
        while (lit[0], not lit[1]) != tuple(facts[b]):
            nxt = next((r for r in rules if tuple(r[0]) == lit and tuple(r[1]) not in seen), None)
            if nxt is None:
                path = None
                break
            path.append(nxt)
            lit = tuple(nxt[1])
            seen.add(lit)
        if path is not None:
            break
    else:
        return None
    sk = lang == "sk"
    ft = lambda f: logic2.fact_text(tuple(f), lang).rstrip(".")
    lo = lambda s: s[0].lower() + s[1:]
    parts = [f"({a + 1}) {lo(ft(facts[a]))}"]
    for r in path:
        parts.append(("podľa pravidla " if sk else "by the rule ") + lo(logic2.rule_text(tuple(map(tuple, r)), lang).rstrip("."))
                     + ", " + ("teda " if sk else "so ") + lo(ft(r[1])))
    parts.append(f"({b + 1}) " + lo(ft(facts[b])) + (" - to si protirečí" if sk else " - they contradict"))
    return "; ".join(parts) + "."


def deduction_way(seed: int) -> tuple[dict, str]:
    """A deduction item and its one-step way (the generator's own words, made again from the same random stream)."""
    it = skills.item("deduction", seed, 0)
    rng = random.Random(f"deduction:{seed}")
    lang = "sk" if rng.random() < 0.6 else "en"
    a, b, _c = rng.sample(skills.NONCE, 3)
    x = rng.choice(skills.NAMES if lang == "sk" else skills.NAMES_EN)
    kind = rng.randrange(3)
    if lang == "sk":
        way = [f"každý {a} je {b}; {x} je {a}; teda {x} je {b}.",
               f"žiadny {a} nie je {b}; {x} je {a}; teda {x} nie je {b}.",
               f"každý {a} je {b}, ale nie každý {b} je {a}; {x} je {b}; teda {x} môže, no nemusí byť {a}."][kind]
    else:
        way = [f"every {a} is a {b}; {x} is a {a}; so {x} is a {b}.",
               f"no {a} is a {b}; {x} is a {a}; so {x} is not a {b}.",
               f"every {a} is a {b}, but not every {b} is a {a}; {x} is a {b}; so {x} may or may not be a {a}."][kind]
    return it, way


def chain(tag: str, i: int, k: int) -> tuple[dict, str]:
    """A chain of k syllogisms and its SHORT way: only what follows at each step (H-T8)."""
    rng = random.Random(f"{tag}:{k}:{i}")
    lang = "sk" if rng.random() < 0.6 else "en"
    w = rng.sample(skills.NONCE, k + 2)
    x = rng.choice(skills.NAMES if lang == "sk" else skills.NAMES_EN)
    kind = rng.randrange(3)
    sk = lang == "sk"
    every = (lambda a, b: f"Každý {a} je {b}.") if sk else (lambda a, b: f"Every {a} is a {b}.")
    prem = [every(w[j], w[j + 1]) for j in range(k - 1)]
    last, end = w[k - 1], w[k]
    is_ = (lambda y: f"{x} je {y}.") if sk else (lambda y: f"{x} is a {y}.")
    steps = [is_(w[j + 1]) for j in range(k - 1)]
    if kind == 0:
        prem.append(every(last, end))
        q = f"{x} je {w[0]}. Čo je {x}?" if sk else f"{x} is a {w[0]}. What is {x}?"
        r, wrong = (f"{x} je {end}", [f"{x} je {w[k + 1]}", f"{x} nie je {end}"]) if sk else (f"{x} is a {end}", [f"{x} is a {w[k + 1]}", f"{x} is not a {end}"])
        steps.append(is_(end))
    elif kind == 1:
        prem.append(f"Žiadny {last} nie je {end}." if sk else f"No {last} is a {end}.")
        q = f"{x} je {w[0]}. Je {x} {end}?" if sk else f"{x} is a {w[0]}. Is {x} a {end}?"
        r, wrong = ("nie", ["áno", "nedá sa určiť"]) if sk else ("no", ["yes", "cannot tell"])
        steps.append(f"{x} nie je {end}." if sk else f"{x} is not a {end}.")
    else:
        prem.append(every(end, last))
        q = f"{x} je {w[0]}. Je {x} určite {end}?" if sk else f"{x} is a {w[0]}. Is {x} surely a {end}?"
        r, wrong = ("nedá sa určiť", ["áno", "nie"]) if sk else ("cannot tell", ["yes", "no"])
        steps.append(f"{x} môže, no nemusí byť {end}." if sk else f"{x} may or may not be a {end}.")
    o, idx = skills._opts(rng, r, wrong)
    return {"prompt": " ".join(prem) + " " + q, "options": o, "answer": idx, "lang": lang, "k": k,
            "rule": ["all-then", "none", "converse-trap"][kind]}, " ".join(steps)


def judge_chains() -> set[str]:
    """The judge's chain items on every sample (skills/deduction/chain-think): never practised - with 12 made-up words
    a short chain of the material can be one of them by chance."""
    from evo.engine import abilities as A

    return {it["prompt"] for s in A.THINK_STARTS for it in A.chain_think_items(A.THINK_N, s)}


def chain_rows(per_k: int = 2000, ks=(2, 3, 4), start: int = 200_000) -> list[str]:
    """The think-chain recipe's chains (H-T8): per_k of each length, written short, none of the judge's."""
    judge, out = judge_chains(), []
    for k in ks:
        i = start
        while len(out) < per_k * (ks.index(k) + 1):
            it, way = chain("train", i, k)
            i += 1
            if it["prompt"] not in judge:
                out.append(_row(it, way, "deduction-chain"))
    return out


# 18.11 H-T11 (the Creator: "áno spusti"): the think-chain variants 1063/1072/1085 taught "no" in chains but also
# started saying it on the converse traps (8/6/15 of 162 lost). Twice the traps (2000 every / 2000 no / 4000 traps,
# chains of 2-4, from 300 000) on a copy of v58, 4000 steps: chains after thinking 0.69 -> 0.978 (replicate 0.658 ->
# 0.97), "no" 11/162 -> 151/162 (10/178 -> 163/178), traps 162/162 and 172/172 kept, nothing worse on either sample.
TRAP_MIX = {"all-then": 2000, "none": 2000, "converse-trap": 4000}


def chain_rows_mixed(counts: dict | None = None, start: int = 300_000) -> list[str]:
    """Chains of 2-4 written short with a given number of each kind (TRAP_MIX: twice the traps), none of the judge's."""
    want = dict(counts or TRAP_MIX)
    judge, got, out, i = judge_chains(), {k: 0 for k in want}, [], start
    while any(got[k] < want[k] for k in want):
        it, way = chain("train", i, 2 + i % 3)
        i += 1
        if it["prompt"] in judge or got.get(it["rule"], 0) >= want.get(it["rule"], 0):
            continue
        got[it["rule"]] += 1
        out.append(_row(it, way, "deduction-chain"))
    return out


def conflict_way_compact(it: dict) -> str | None:
    """Patch 222 (the Creator 24.11): the full way without the rule written out again - each derived lamp keeps the
    mark "by the rule, so ..." (what tells a derived fact from an observation: with the bare short way the direct
    contradictions of depth 0 fell, diag 215), the ending of the full way. The full way of depth 2-3 is 86 / 115
    tokens and the judge's cap is 80 (cut 20-36 %, patch 221)."""
    got = conflict_path(it)
    if got is None:
        return None
    a, b, path = got
    facts, lang = it["struct"]["facts"], it["lang"]
    sk = lang == "sk"
    ft = lambda f: logic2.fact_text(tuple(f), lang).rstrip(".")
    lo = lambda s: s[0].lower() + s[1:]
    parts = [f"({a + 1}) {lo(ft(facts[a]))}"]
    parts += [("podľa pravidla teda " if sk else "by the rule so ") + lo(ft(r[1])) for r in path]
    parts.append(f"({b + 1}) " + lo(ft(facts[b])) + (" - to si protirečí" if sk else " - they contradict"))
    return "; ".join(parts) + "."


WAYS = {"short": conflict_way_short, "full": None, "compact": conflict_way_compact}   # "full": conflict_way (below)


def _row(it: dict, way: str, topic: str) -> str:
    return json.dumps({"lang": it["lang"], "prompt": it["prompt"], "text": "<think>" + way + "</think>" + it["options"][it["answer"]],
                       "source": "skills-think", "topic": topic, "help": "postup vypísal riešič (vonkajšia pomoc)"}, ensure_ascii=False)


def rows(kind: str, n: int, seed: int = 0) -> list[str]:
    """n thinking rows for one kind, never one of the reserved items (exam, replicate, the judge's thinking items)."""
    out: list[str] = []
    if kind == "conflict":
        exam = {e["prompt"] for e in skills.exam_items("conflict", 400)} | {e["prompt"] for e in skills.exam_items("conflict", 200, start=1000)}
        s = 760_000 + (seed * 7919) % 200_000
        while len(out) < n:
            it = skills.item("conflict", s, 0)
            s += 1
            if it["prompt"] in exam:
                continue
            way = conflict_way(it)
            if way:
                out.append(_row(it, way, "conflict"))
    elif kind == "deduction":
        exam = {e["prompt"] for e in skills.exam_items("deduction", 400)} | {e["prompt"] for e in skills.exam_items("deduction", 200, start=1000)}
        from evo.engine import abilities as _A                  # 19.11: nor the judge's deduction/think items
        exam |= {it["prompt"] for smp in _A.THINK_STARTS for it in _A.deduction_think_items(_A.THINK_N, smp)}
        s = 800_000 + (seed * 7919) % 100_000
        while len(out) < n * 2 // 3:
            it, way = deduction_way(s)
            s += 1
            if it["prompt"] not in exam:
                out.append(_row(it, way, "deduction"))
        i = 200_000 + (seed * 7919) % 100_000
        judge = judge_chains()
        while len(out) < n:                            # and chains of 2-4, written short (H-T8)
            it, way = chain("train", i, 2 + i % 3)
            i += 1
            if it["prompt"] not in judge:
                out.append(_row(it, way, "deduction-chain"))
    else:
        raise ValueError(f"no way-writer for {kind}")
    return out


# Patch 209 (the Creator 21.11): the contradiction from the shallow to the deep. Practice items from seeds of their
# own (CURR_SEED + ...), never the judge's (exam, thinking samples) nor the gate's (abilities.gate_items).
CURR_SEED = 1_500_000


def conflict_items(n: int, seed: int, depths=None, like=None, avoid: set | None = None):
    """Conflict items of the given depths (or like the given features: depth, observations, lang - the core's own
    errors, mechanism B), from CURR_SEED + a stream of the seed."""
    from evo.engine import abilities as _A

    avoid = set(avoid or ()) | {e["prompt"] for e in skills.exam_items("conflict", 400)} \
        | {e["prompt"] for e in skills.exam_items("conflict", 200, start=1000)} | _A.gate_prompts()
    out, s, want = [], CURR_SEED + (seed % 1000) * 50_000, list(like or [])
    tries = 0
    while len(out) < n and tries < 400 * max(1, n):
        tries += 1
        it = skills.item("conflict", s, 0)
        s += 1
        f = it.get("feat") or {}
        if it["prompt"] in avoid or (depths is not None and f.get("depth") not in depths):
            continue
        if want:
            k = len(out) % len(want)
            w = want[k]
            if (f.get("depth"), f.get("observations"), it["lang"]) != (w.get("depth"), w.get("observations"), w.get("lang")):
                if tries % 50:                 # a rare feature: after 50 misses any item of its depth will do
                    continue
                if f.get("depth") != w.get("depth"):
                    continue
        out.append(it)
    return out


def curriculum_rows(level: int, n: int, seed: int, way: str = "short", others_share: float = 0.4,
                    deep_share: float = 0.0, like=None) -> list[str]:
    """n rows of one level of the curriculum: depth `level`, others_share spread evenly over the OTHER depths, and
    deep_share more of depth 3 (raised when the deep-only control beat the curriculum). like: the core's errors (B).
    Patch 212 (22.11): a pure level 0 (100 % direct contradictions) made depth 1 worse in 6 of 6 attempts (-10 to -23
    of 137), the deep-only control made depth 0 worse (-41 of 111) - no level is pure, both ways."""
    # patch 210: the way may differ by depth ({depth: "short" | "full"}) - the full way where it fits the cap, if the
    # short one hurt the shallow levels
    # 23.11: the state file keeps the keys as text ("0") - read back after a restart they matched no depth and the
    # full way was silently dropped
    ways = {int(k): v for k, v in way.items()} if isinstance(way, dict) else {k: way for k in range(4)}
    write = lambda it: (WAYS.get(ways.get(it["feat"]["depth"], "short")) or conflict_way)(it)
    way = "short" if all(v == "short" for v in ways.values()) else "mixed"
    k_deep = int(n * deep_share) if level < 3 else 0
    others = [d for d in range(4) if d != level]
    each = int(n * others_share) // len(others)
    plan = [((level,), n - each * len(others) - k_deep)] + [((d,), each) for d in others if each] \
        + ([((3,), k_deep)] if k_deep else [])
    out = []
    for i, (depths, k) in enumerate(plan):
        mine = [w for w in (like or []) if w.get("depth") in depths]
        for it in conflict_items(k, seed * 7 + i, depths, like=mine or None):
            w = write(it)
            if w:
                out.append(_depth_row(it, w, f"conflict-curriculum-{way}"))
    return out


def _depth_row(it: dict, way: str, topic: str) -> str:
    return json.dumps({**json.loads(_row(it, way, topic)), "depth": it["feat"]["depth"]}, ensure_ascii=False)


def control_rows(n: int, seed: int, way: str = "short") -> list[str]:
    """The control group of 209: only the deep (depth 2-3), the same way and as many rows."""
    write = conflict_way_short if way == "short" else conflict_way
    return [_depth_row(it, w, f"conflict-control-{way}") for it in conflict_items(n, seed * 7 + 5, (2, 3)) if (w := write(it))]


def fresh_rows(metric: str, seed: int, n: int = 6000) -> list[str]:
    """New thinking rows for one judged thinking metric, from a seed of its own (the core's practice when every
    recipe rests - the Creator 18.11: "nemôže tam vznikať výpadok učenia"); never one of the judge's items."""
    if metric.endswith("/chain-think"):
        k = n // 4
        return chain_rows_mixed({"all-then": k, "none": k, "converse-trap": 2 * k}, start=400_000 + (seed * 9973) % 4_000_000)
    kind = metric.split("/")[1]
    if kind not in KINDS:
        raise ValueError(f"no way-writer for {metric}")
    return rows(kind, n, seed)


# 19.11 (review of 444 attempts since 5.11): 34 were refused because conflict/think got worse and 34 because
# deduction/think did - no material outside the thinking recipes held a single thinking row, so every other training
# wore the thinking away. A small replay of thinking (fixed seeds of its own, never the judge's items) goes into every
# material and into the common extra rows of every training.
REPLAY_DIR = "data/think_replay_v1"


def replay_rows(n: int = 1500, seed: int = 4242, conflict: bool = True) -> list[str]:
    """n conflict + n deduction (one step and short chains) + n chains with twice the traps, all with their way.
    conflict=False (patch 224): without the conflict rows - a class of conflict errors gets only its own."""
    k = n // 4
    return (rows("conflict", n, seed) if conflict else []) + rows("deduction", n, seed) + chain_rows_mixed(
        {"all-then": k, "none": k, "converse-trap": n - 2 * k}, start=9_000_000)


def write_replay(root: str = REPLAY_DIR, n: int = 1500) -> int:
    from pathlib import Path

    d = Path(root)
    d.mkdir(parents=True, exist_ok=True)
    r = replay_rows(n)
    (d / "material.jsonl").write_text("\n".join(r) + "\n", encoding="utf-8")
    return len(r)
