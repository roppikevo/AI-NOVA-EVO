"""
Abilities: what NOVA can do, measured the same way every time, kept for every champion - the director's measure of
whether it is getting better or worse, and the reason it does not rest while something got worse.

The suite (fixed; it never changes with what was learned):
  skills/<kind>/new        8 kinds of thinking, fresh items in the material's form (evo.learning.skills)
  skills/<kind>/form       the same in a form of the question never trained (calibrated scoring)
  rulelab/<part>           relations and order: new problems, unseen phrasing, unseen words, deeper chains
  selfwrite/chain          writing its own tasks (the Creator 7.11)
  skills/conflict/think    conflict after its own thinking, the options as sentences (the Creator 12.11)
  skills/deduction/think   deduction after its own thinking, half in the unseen question form (the Creator 12.11)
Every metric keeps the answer of every item, so two cores are compared item by item (exact McNemar test) with
Holm's correction over the whole suite - a difference that chance makes in one of twenty metrics is not a result.

    python -m evo.engine.abilities measure <checkpoint> --name NOVA8-53M-v3     # adds to evo/director/abilities.jsonl
    python -m evo.engine.abilities show                                           # the champion's standing, weak spots
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

BOARD = Path("evo/director/abilities.jsonl")
N_ITEMS = 200
TARGET = 0.90            # what "can do it" means for a skill that can be mastered; below it the metric is a weak spot

# The Creator (15.10): 90-99 % is the goal for single, masterable skills - not a universal bar for all reasoning.
#   mastery   a defined skill on new items of the trained kind (skills/<kind>/new, rulelab/same): goal >= TARGET
#   frontier  the edges: an unknown form of the question, unseen words, longer chains, a kind never trained
#             (deduction): no fixed bar - the goal is a confirmed improvement and never a loss
FRONTIER = ("/form", "rulelab/phrasing", "rulelab/words", "rulelab/deeper", "skills/deduction/")


def kind_of(metric: str) -> str:
    return "frontier" if any(f in metric for f in FRONTIER) else "mastery"


SAMPLES = {"select": 0, "confirm": 200, "replicate": 1000}

# The Creator 7.11 ("súhlasím so zmenou sudcu", with his conditions): writing its own tasks is an ability of its own.
#   measured as the others: 500 tasks per sample, each made again from a fixed seed (select 42, replicate 43, confirm
#   44 - the confirmation is never used for a decision), item by item with McNemar + Holm over the whole suite
#   one metric among the others: never combined into one score, no larger weight; text and every other ability
#   still may not get worse (the judge's rules, unchanged)
#   a good task: the checker accepts it (well-formed, consistent, about the lamps it names, the solver can answer it),
#   it has thinking in it (trivial(): a fact about a lamp of its rules, no rule about one lamp only),
#   it is not a reserved item, not one of the examples it saw, not a near copy of one (similarity >= 0.8) and not
#   a task it has practised on (written from memory) - the same checker as its own practice, no answer quota
#   target 0.25 (where it stood at v28-v36), cap 0.50: a champion at the cap is not let in on more writing
WRITING = "selfwrite/chain"
WRITE_N = 500
WRITE_SEEDS = {"select": 42, "replicate": 43, "confirm": 44}
WRITE_TARGET, WRITE_CAP = 0.25, 0.50
WRITE_STAGE = 0.10      # the Creator 7.11: a first stage on the way to the target (the strict measure: v54 at 0.03)
WRITE_OWN_BELOW = 0.8
# 7.11, the Creator's check by hand ("manuálne overiť 100 úloh"): of the 49 tasks of v54 the first rule counted, 46
# were "cannot tell" and 34 of them only because the fact was about a lamp no rule names ("If K is off, G is on.
# Lamp M is on. Is G on?") - a task with no thinking in it. A good task also has a fact about a lamp of its rules and
# no rule about one lamp only ("If C is off, C is off")


def trivial(c: dict) -> str | None:
    """Why a checked task has no thinking in it (None: it has) - the same rule as the core's own practice."""
    from evo.learning import logic2

    return logic2.trivial(c)
# reserved item ranges: the judge decides on "select"; "confirm" is never used for any decision - it only confirms a
# result (the Creator's rule 5/9); "replicate" (items 1000-1199, in no material, no diagnosis, no exam) must show the
# same change before an ability counts as better or worse (the Creator 22.10: a skill at chance, logic-if/form, swung
# 0.27-0.63 between nearly equal cores - champions were let in on its peaks and nearly every attempt after was refused)
KEEP = ("accuracy", "chance", "correct", "feat", "margin")

# The Creator 23.10 (audit of the judge): a change that is confined to the items of ONE right answer is a shift of the
# core's preference for that answer, not a skill gained or lost. logic-if/form: every core gets "yes" always right and
# "no" never (0/67); only the 44+12 "cannot tell" items flip all together between 0 % and 100 % - McNemar counted them
# as 56 independent pieces of evidence (p < 0.001) and 27 of 37 attempts after NOVA8-88M-v3-v4 were refused for it,
# while v2 and v4 had been let in on the same flip the other way. Now: the answer class with the largest change is
# set aside; if the rest shows no change in the same direction, it is recorded as a preference shift and counts
# neither as better nor as worse (both ways - a champion is not let in on a flip either).
SHIFT_P_REST = 0.25
ANSWER_CLASS = {"áno": "yes", "yes": "yes", "nie": "no", "no": "no", "nedá sa určiť": "cannot tell", "cannot tell": "cannot tell",
                "záver je správny": "valid", "the conclusion is right": "valid",
                "záver z toho neplynie": "does not follow", "the conclusion does not follow": "does not follow",
                "záver odporuje podmienkam": "contradicts", "the conclusion contradicts the premises": "contradicts"}


def _options(metric: str, n: int, sample: str = "select") -> tuple[list[list[str]], list[int]] | None:
    """Every item's options (as class names) and the place of the right one - the items made again from their seeds,
    the same ones the measurement used; None for a metric it cannot tell."""
    start = SAMPLES.get(sample, 0)
    parts = metric.split("/")
    try:
        if metric == THINK:
            items = think_items(n, sample)                      # the class: the place of the right pair among the options
            return [[str(j) for j in range(len(it["options"]))] for it in items], [it["answer"] for it in items]
        if metric in (THINK_DED, THINK_CHAIN):
            items = THINK_ITEMS[metric](n, sample)
        elif parts[0] == "skills" and len(parts) == 3:
            from evo.learning import skills

            items = skills.exam_items(parts[1], n, fmt=1 if parts[2] == "form" else 0, start=start)
        elif parts[0] == "rulelab" and len(parts) == 2:
            from evo.learning import rulelab

            ans = [it["answer"] for it in rulelab.exam_items(parts[1], n, start)]
            return [[a if a in ANSWER_CLASS else "a person"] for a in ans], [0] * len(ans)      # who is first/last: one class
        else:
            return None
    except Exception:
        return None
    return [list(map(str, it["options"])) for it in items], [it["answer"] for it in items]


def _cls(a: str) -> str:
    return ANSWER_CLASS.get(str(a).strip().lower(), str(a).strip().lower())


def answer_classes(metric: str, n: int, sample: str = "select") -> list[str] | None:
    """The right answer of every item of a metric, in one class across the languages; None for a metric it cannot tell."""
    o = _options(metric, n, sample)
    return None if o is None else [_cls(opts[i]) for opts, i in zip(*o)]


def option_classes(metric: str, n: int, sample: str = "select") -> list[set[str]] | None:
    """The classes of every item's WRONG options (the answers that would be a mistake there); None if it cannot tell."""
    o = _options(metric, n, sample)
    if o is None:
        return None
    return [{_cls(x) for j, x in enumerate(opts) if j != i} for opts, i in zip(*o)]


# The Creator 14.11 19:13 ("(b) úprava pravidla o posune preferencie – áno"): H-T9 - the core learned from its own
# thinking, deduction answered at once 0.645 -> 0.875, all of it on the "no" items (0/71 -> 46/71), so the rule above
# set it aside as a preference shift. But on the items where "no" is a WRONG option (the converse trap) it stayed
# 66/66 - it did not start to say "no" blindly. Now: a shift towards better counts as better when the items that
# offer the shifted answer as a wrong option did not get worse (at least SHIFT_TRAPS of them). The Creator 15.11
# ("súhlasím"): "not worse" = not significantly worse, one-sided exact McNemar p > SHIFT_P_REST (the rest's own bar) -
# attempt 1060 (think-chain, chains after thinking 0.69 -> 0.974) lost 1 of its 162 traps and was set aside for it.
# A preference would also show there; a skill does not. A shift towards worse is still only recorded. Not when an
# answer is still never given right after it (never_right: 23.10 logic-if/form, "no" 0/67 - its traps were lost before,
# so they could not fall; the flip of "cannot tell" must not let a champion in).
SHIFT_TRAPS = 20


def traps_hold(a: str, b: str, wrong: list[set[str]] | None, answer: str, min_items: int = SHIFT_TRAPS,
               p_worse: float = SHIFT_P_REST) -> dict | None:
    """On the items where `answer` is a wrong option: how many were lost and gained from a to b; None if fewer than
    min_items such items (or the classes do not fit)."""
    if not wrong or len(wrong) != len(a) or len(a) != len(b):
        return None
    idx = [i for i, w in enumerate(wrong) if answer in w]
    if len(idx) < min_items:
        return None
    from evo.learning.skills import mcnemar

    lost = sum(a[i] == "1" and b[i] == "0" for i in idx)
    gained = sum(a[i] == "0" and b[i] == "1" for i in idx)
    m = mcnemar("".join(a[i] for i in idx), "".join(b[i] for i in idx))
    worse_p = m["p"] / 2 if lost > gained else 1 - m["p"] / 2       # one-sided: did the traps get worse?
    return {"items": len(idx), "lost": lost, "gained": gained, "before": sum(a[i] == "1" for i in idx),
            "after": sum(b[i] == "1" for i in idx), "worse_p_one_sided": round(worse_p, 3), "hold": worse_p > p_worse}


def preference_shift(a: str, b: str, classes: list[str], up: bool, p_rest: float = SHIFT_P_REST) -> dict | None:
    """Is the change from a to b (up = better) confined to the items of one right answer? Then a dict describing the
    shift, else None. The class with the largest change in that direction is set aside; the rest must not show a
    change in the same direction (one-sided exact McNemar p > p_rest)."""
    from evo.learning.skills import mcnemar

    if not classes or len(classes) != len(a) or len(a) != len(b) or len(set(classes)) < 2:
        return None
    sign = 1 if up else -1
    net: dict[str, int] = {}
    for x, y, c in zip(a, b, classes):
        net[c] = net.get(c, 0) + sign * ((y == "1") - (x == "1"))
    top = max(net, key=net.get)
    if net[top] <= 0:
        return None
    ra = "".join(x for x, c in zip(a, classes) if c != top)
    rb = "".join(y for y, c in zip(b, classes) if c != top)
    m = mcnemar(ra, rb)
    toward = m["only_b"] > m["only_a"] if up else m["only_a"] > m["only_b"]
    one_sided = m["p"] / 2 if toward else 1 - m["p"] / 2
    if one_sided <= p_rest:
        return None
    return {"answer": top, "changed": net[top], "of": classes.count(top), "rest_lost": m["only_a"], "rest_gained": m["only_b"],
            "rest_p_one_sided": round(one_sided, 3), "direction": "better" if up else "worse"}


def never_right(metric: str, row: dict, min_items: int = 10) -> list[str]:
    """Right answers the core never gives on a metric (e.g. logic-if/form: "no" 0 of 67) - it has not learned the skill,
    whatever its accuracy says."""
    correct = row.get("correct") or ""
    classes = answer_classes(metric, len(correct))
    if not classes:
        return []
    out = []
    for c in sorted(set(classes) & set(ANSWER_CLASS.values())):      # the logical answers (yes / no / cannot tell, ...)
        idx = [i for i, x in enumerate(classes) if x == c]
        if len(idx) >= min_items and not any(correct[i] == "1" for i in idx):
            out.append(c)
    return out


# The Creator 12.11 ("povoľujem zmenu sudcu"): conflict after thinking is an ability of its own.
#   H-C2/H-C4 (11.11): with the observations as sentences instead of numbers v54/v55 stand at chance (0.26-0.29) -
#   the direct answer had learned the form of the number options, not the conflict. H-T1: a copy of v55 that writes
#   its way first (<think> ... </think>) found the pair in sentences 0.545 (select) / 0.44 (confirmation).
#   measured as the others: 500 items per sample from fixed seeds of their own (EXAM_SEED + 5000 / 6000 / 7000 -
#   never in any material, which comes from seeds below EXAM_SEED; the confirmation is never used for a decision),
#   item by item with McNemar + Holm over the whole suite; one metric among the others, no larger weight
#   the core thinks greedily (at most THINK_CAP tokens, stopped at </think>), then the option most likely after its
#   thinking is its answer (the exam's plain rule); the options are the two observations as sentences
#   the direct metrics (skills/conflict/new, /form) are measured as before
THINK = "skills/conflict/think"
THINK_N = 500
THINK_STARTS = {"select": 5000, "replicate": 6000, "confirm": 7000}
THINK_CAP = 80
_OBS = None


def sentence_options(it: dict) -> dict | None:
    """A conflict item with each option ("2 and 3") written as the two observations it names; None if it cannot be."""
    import re

    global _OBS
    _OBS = _OBS or re.compile(r"\((\d)\)\s*([^()]*?\.)")
    obs = {int(n): s.strip().rstrip(".") for n, s in _OBS.findall(it["prompt"])}
    sep = " a " if it["lang"] == "sk" else " and "
    new = []
    for o in it["options"]:
        nums = [int(x) for x in re.findall(r"\d", o)]
        if len(nums) != 2 or any(n not in obs for n in nums):
            return None
        new.append(obs[nums[0]] + sep + obs[nums[1]][0].lower() + obs[nums[1]][1:])
    return {**it, "options": new}


def think_items(n: int = THINK_N, sample: str = "select") -> list[dict]:
    """The fixed items of the thinking metric: conflict items from their own seeds, options as sentences."""
    from evo.learning import skills

    out, i, start = [], 0, skills.EXAM_SEED + THINK_STARTS[sample]
    while len(out) < n and i < 4 * n:
        it = sentence_options(skills.item("conflict", start + i, 0))
        i += 1
        if it is not None:
            out.append(it)
    return out


# The Creator 12.11 20:02 ("súhlasím so zmenou sudcu – s podmienkou, že sudca bude merať aj po premýšľaní"; only
# where thinking was shown to help on both samples): deduction after thinking. H-T2/H-T3 (two copies of v56): 0.65 ->
# 1.00 on the select and the confirmation items; H-T4: in the question form never practised (fmt 1) 0.59 -> 0.905 /
# 0.975 - so half the items are in that form (the three fixed patterns alone would make 1.00 too easy a bar)
THINK_DED = "skills/deduction/think"


def deduction_think_items(n: int = THINK_N, sample: str = "select") -> list[dict]:
    """Deduction items from their own seeds (as THINK's): every second one in the unseen question form (fmt 1)."""
    from evo.learning import skills

    start = skills.EXAM_SEED + THINK_STARTS[sample]
    return [skills.item("deduction", start + i, i % 2) for i in range(n)]


# The Creator 14.11 19:13 ("(a) nová metrika reťaze po premýšľaní – áno"): chains of syllogisms after thinking.
# H-T8 (a copy of v57, chains of 2-4 written short): a chain of 5, never practised, 0.64 -> 0.987. Chains of 2-6:
# every second item longer (5-6) than any chain in the thinking material (2-4), so it measures transfer, not memory;
# its own tag - the material's chains are made with the tag "train" (evo.learning.thinking.rows)
THINK_CHAIN = "skills/deduction/chain-think"


def chain_think_items(n: int = THINK_N, sample: str = "select") -> list[dict]:
    """Chains of 2-4 (even items) and 5-6 (odd items) syllogisms, from their own seeds."""
    from evo.learning import thinking

    out = []
    for i in range(n):
        k = 2 + (i // 2) % 3 if i % 2 == 0 else 5 + (i // 2) % 2
        it, _way = thinking.chain(f"judge-chain:{THINK_STARTS[sample]}", i, k)
        out.append({**it, "feat": {"depth": k, "rule": it["rule"]}})
    return out


# Patch 209: the gate of the curriculum - conflict items of its own seeds (EXAM_SEED + GATE_START + i, never the
# judge's thinking samples 5000-7499 nor the exam's), about GATE_N / 4 of every depth. The curriculum's levels are
# decided here, so the judge's items stay out of every decision but the judge's own.
GATE_START, GATE_N = 9000, 400


def gate_items(n: int = GATE_N) -> list[dict]:
    from evo.learning import skills

    out, i = [], 0
    while len(out) < n and i < 4 * n:
        it = sentence_options(skills.item("conflict", skills.EXAM_SEED + GATE_START + i, 0))
        i += 1
        if it is not None:
            out.append(it)
    return out


_GATE_PROMPTS: set | None = None


def gate_prompts() -> set:
    global _GATE_PROMPTS
    if _GATE_PROMPTS is None:
        from evo.learning import skills

        _GATE_PROMPTS = {skills.item("conflict", skills.EXAM_SEED + GATE_START + i, 0)["prompt"] for i in range(4 * GATE_N)}
        _GATE_PROMPTS |= {it["prompt"] for smp in THINK_STARTS for it in think_items(THINK_N, smp)}
    return _GATE_PROMPTS


def measure_gate(checkpoint: str, tokenizer: str, n: int = GATE_N, device: str = "auto", cap: int = THINK_CAP) -> dict | None:
    """cap: the thinking budget - THINK_CAP as the judge's; another only as a diagnostic (patch 210), never a decision."""
    return measure_think(checkpoint, tokenizer, n, device, metric=THINK, items=gate_items(n), cap=cap)


THINK_ITEMS = {THINK: lambda n, sample: think_items(n, sample), THINK_DED: lambda n, sample: deduction_think_items(n, sample),
               THINK_CHAIN: lambda n, sample: chain_think_items(n, sample)}
THINK_METRICS = tuple(THINK_ITEMS)


def think_once(model, tok, it: dict, device: str, cap: int = THINK_CAP, cut: list | None = None) -> str:
    """The core's own thinking after the question (greedy, at most `cap` tokens, until </think>). cut (patch 221): gets
    True when the cap stopped the thinking before the core closed it itself."""
    from nova.stepper import Writer
    from nova.tokenizer import END_THINK_ID, EOS_ID, THINK_ID

    ids = [tok.lang_id(it["lang"])] + tok.encode(it["prompt"] + "\n") + [THINK_ID]
    w, out, closed = Writer(model, ids, device), [], False
    for _ in range(cap):
        nxt = int(w.logits.argmax())
        if nxt in (END_THINK_ID, EOS_ID):
            closed = True
            break
        out.append(nxt)
        w.push(nxt)
    if cut is not None:
        cut.append(not closed)
    return tok.decode(out, skip_special=True)


def measure_think(checkpoint: str, tokenizer: str, n: int = THINK_N, device: str = "auto", sample: str = "select",
                  metric: str = THINK, items: list[dict] | None = None, cap: int = THINK_CAP,
                  keep_thoughts: bool = False) -> dict | None:
    """A thinking metric (THINK_METRICS); None if the tokenizer has no thinking tokens."""
    import torch

    from evo.learning import skills
    from nova.generate import load_checkpoint_model
    from nova.tokenizer import NovaTokenizer

    tok = NovaTokenizer.load(tokenizer)
    if not tok.has_think:
        return None
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model, _ = load_checkpoint_model(checkpoint)
    model = model.float().to(device).eval()
    items = items if items is not None else THINK_ITEMS[metric](n, sample)
    with torch.no_grad():
        cuts: list = []
        why = [think_once(model, tok, it, device, cap, cuts) for it in items]
        ctx = [{**it, "prompt": it["prompt"] + "\n<think>" + w + "</think>", "sep": ""} for it, w in zip(items, why)]
        picks = skills.score_options(model, tok, ctx, device, batch=8)       # 8: long contexts on a 7.6 GB card
    del model
    correct = "".join(str(int(p == it["answer"])) for p, it in zip(picks, items))
    chance = sum(1 / len(it["options"]) for it in items) / max(1, len(items))
    extra = {"thoughts": why} if keep_thoughts else {}              # patch 228: the probe's columns read them
    return {**extra, "accuracy": round(correct.count("1") / max(1, len(items)), 4), "chance": round(chance, 4), "correct": correct,
            "feat": [{"lang": it["lang"], "depth": (it.get("feat") or {}).get("depth"), "rule": (it.get("feat") or {}).get("rule"),
                      "fmt": it.get("fmt", 0), "thought": len(w), "cut": int(c), **steps_feat(it, w)} for it, w, c in zip(items, why, cuts)]}


# Patch 219 (the Creator 23.11, "ok sprav"): the foundation, reported beside the judge, never judged. Does thinking
# carry over to a kind it was never practised on? The same items (the select sample of skills/<kind>/new) answered at
# once and after the core's own thinking - paired, McNemar.
TRANSFER_KINDS = ("logic-if", "ordering")


def measure_transfer(checkpoint: str, tokenizer: str, n: int = N_ITEMS, device: str = "auto",
                     kinds: tuple = TRANSFER_KINDS) -> dict:
    import torch

    from evo.learning import skills
    from evo.learning.skills import mcnemar
    from nova.generate import load_checkpoint_model
    from nova.tokenizer import NovaTokenizer

    tok = NovaTokenizer.load(tokenizer)
    if not tok.has_think:
        return {}
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model, _ = load_checkpoint_model(checkpoint)
    model = model.float().to(device).eval()
    out = {}
    with torch.no_grad():
        for kind in kinds:
            items = skills.exam_items(kind, n)
            direct = skills.score_options(model, tok, items, device, batch=8)
            cuts: list = []
            why = [think_once(model, tok, it, device, cut=cuts) for it in items]
            ctx = [{**it, "prompt": it["prompt"] + it.get("sep", "\n") + "<think>" + w + "</think>", "sep": ""}
                   for it, w in zip(items, why)]
            after = skills.score_options(model, tok, ctx, device, batch=8)
            a = "".join(str(int(p == it["answer"])) for p, it in zip(direct, items))
            b = "".join(str(int(p == it["answer"])) for p, it in zip(after, items))
            t = mcnemar(a, b)
            out[f"transfer/{kind}"] = {"direct": round(a.count("1") / n, 4), "think": round(b.count("1") / n, 4),
                                       "gain": round((b.count("1") - a.count("1")) / n, 4), "p": t["p"],
                                       "only_direct": t["only_a"], "only_think": t["only_b"],
                                       "correct_direct": a, "correct_think": b,
                                       "useknute": round(sum(cuts) / n, 4)}
    del model
    return out


def foundation(board: dict, items_conflict: list[dict] | None = None) -> dict:
    """Patch 219: the two foundation measures that need no new inference, from a board:
    binding     a fact in the trained form and in a form never trained (skills/recall new vs form) + every kind's form/new
    negation    conflict after thinking by the number of state changes (on <-> off) along the chain, and from an "off"
                start - a chain that cannot carry "not" falls with every change"""
    from evo.learning import thinking

    out: dict = {}
    rn, rf = (board.get("skills/recall/new") or {}).get("accuracy"), (board.get("skills/recall/form") or {}).get("accuracy")
    if rn is not None and rf is not None:
        out["binding"] = {"recall_new": rn, "recall_form": rf, "gap": round(rn - rf, 4)}
    kinds = sorted({k.split("/")[1] for k in board if k.startswith("skills/") and k.endswith("/new")})
    out["form_over_new"] = {k: round(board[f"skills/{k}/form"]["accuracy"] / max(1e-9, board[f"skills/{k}/new"]["accuracy"]), 3)
                            for k in kinds if f"skills/{k}/form" in board}
    e = board.get(THINK) or {}
    if e.get("correct"):
        items = items_conflict if items_conflict is not None else think_items(len(e["correct"]), "select")
        flips: dict[str, list[int]] = {}
        start: dict[str, list[int]] = {}
        for it, ok in zip(items, e["correct"]):
            got = thinking.conflict_path(it)
            if not got or not got[2]:
                continue
            a, _b, path = got
            f = sum(1 for r in path if bool(r[0][1]) != bool(r[1][1]))
            key = "0" if f == 0 else ("1" if f == 1 else "2+")
            flips.setdefault(key, [0, 0])
            flips[key][0] += ok == "1"
            flips[key][1] += 1
            sk = "off" if not it["struct"]["facts"][a][1] else "on"
            start.setdefault(sk, [0, 0])
            start[sk][0] += ok == "1"
            start[sk][1] += 1
        out["negation"] = {"by_changes": {k: {"right": v[0], "n": v[1], "accuracy": round(v[0] / v[1], 4)} for k, v in flips.items()},
                           "chain_start": {k: {"right": v[0], "n": v[1], "accuracy": round(v[0] / v[1], 4)} for k, v in start.items()},
                           "note": "depth >= 1 only (a direct contradiction has no chain)"}
    return out


def steps_feat(it: dict, thought: str) -> dict:
    """Patch 209: the intermediate steps of a conflict item in the core's thinking - recorded, decides nothing."""
    try:
        c = steps_check(it, thought)
    except Exception:
        return {}
    return {"steps": [c["required"], c["found"], c["bad"], int(c["first"])]} if c else {}


def steps_check(it: dict, thought: str) -> dict | None:
    """Patch 209: the steps a conflict item requires - every lamp state that follows along the rules from one
    observation to the contradiction (depth k: k steps) - and whether the core's thinking states them (found) or states
    the opposite of one before the last (bad: a step that contradicts the derivation). ok: at least STEPS_OK of them
    found and none bad (with 2-3 steps that is all of them). None for an item without its structure."""
    from evo.learning import logic2, thinking

    if not it.get("struct"):
        return None
    got = thinking.conflict_path(it)
    if got is None:
        return None
    _a, _b, path = got
    text = " ".join(str(thought or "").lower().split())
    lit = lambda l: logic2.lit(tuple(l), it["lang"]).lower()
    derived = [tuple(r[1]) for r in path]
    found = sum(1 for d in derived if lit(d) in text)
    bad = sum(1 for d in derived[:-1] if lit((d[0], not d[1])) in text)
    need = math.ceil(STEPS_OK * len(derived))
    first = bool(derived) and lit(derived[0]) in text and lit((derived[0][0], not derived[0][1])) not in text
    return {"required": len(derived), "found": found, "bad": bad, "ok": found >= need and bad == 0, "first": first}


STEPS_OK = 0.8


def writing_tasks(n: int = WRITE_N, sample: str = "select") -> list[dict]:
    """The fixed writing items of a sample: the language, the 3 example tasks shown and the sampling seed of each."""
    import random

    from evo.learning import selfwrite

    pool = selfwrite.diagnostic_items()
    base = WRITE_SEEDS[sample]
    out = []
    for i in range(n):
        seed = base * 1_000_003 + i
        rng = random.Random(seed)
        lang = rng.choice(["sk", "en"])
        p = [w for w in pool if w["lang"] == lang] or pool
        out.append({"seed": seed, "lang": lang, "examples": rng.sample(p, min(3, len(p)))})
    return out


def measure_writing(checkpoint: str, tokenizer: str, n: int = WRITE_N, device: str = "auto", sample: str = "select",
                    keep_texts: bool = False) -> dict:
    """The writing ability (WRITING): of n tasks the core writes, how many are good (see WRITE_*)."""
    import torch

    from evo.learning import logic2, selfwrite
    from nova.generate import load_checkpoint_model
    from nova.tokenizer import NovaTokenizer

    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model, _ = load_checkpoint_model(checkpoint)
    model = model.float().to(device).eval()
    tok = NovaTokenizer.load(tokenizer)
    avoid = selfwrite.reserved_texts("chain") | selfwrite.practised_prompts()
    correct, feats, texts = [], [], []
    for it in writing_tasks(n, sample):
        torch.manual_seed(it["seed"])
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(it["seed"])
        with torch.no_grad():
            text = selfwrite.write_one(model, tok, it["examples"], it["lang"], device=device)
        ex = it["examples"]
        c = logic2.check(text, avoid=avoid | {" ".join(e["prompt"].split()) for e in ex})
        why = trivial(c) if c is not None else None
        good = c is not None and why is None and selfwrite.similarity(text, ex) < WRITE_OWN_BELOW
        correct.append("1" if good else "0")
        feats.append({"lang": it["lang"], "valid": c is not None, "trivial": why is not None})
        if keep_texts:
            texts.append(text)
    del model
    row = {"accuracy": round(correct.count("1") / max(1, n), 4), "chance": 0.0, "correct": "".join(correct), "feat": feats}
    if keep_texts:
        row["texts"] = texts
    return row


def measure(checkpoint: str, tokenizer: str, n: int = N_ITEMS, device: str = "auto", sample: str = "select",
            writing: bool = True, think: bool = True, only: list[str] | None = None) -> dict[str, dict]:
    """only (patch 218, the shadow): just these metrics - the thinking ones alone are measured alone (minutes); any other
    brings the skills and RuleLab exams whole (they are measured together)."""
    from evo.learning import rulelab, skills

    start = SAMPLES[sample]
    out: dict[str, dict] = {}
    if only is not None:
        rest = [m for m in only if m not in THINK_METRICS and m != WRITING]
        for metric in THINK_METRICS:
            if metric in only:
                row = measure_think(checkpoint, tokenizer, device=device, sample=sample, metric=metric)
                if row is not None:
                    out[metric] = row
        if WRITING in only:
            out[WRITING] = measure_writing(checkpoint, tokenizer, device=device, sample=sample)
        if not rest:
            return out
        full = measure(checkpoint, tokenizer, n, device, sample, writing=False, think=False)
        return {**out, **{k: v for k, v in full.items() if k in rest}}
    s = skills.exam(checkpoint, tokenizer, n, device=device, parts=("new", "format_cal"), start=start)
    for kind, row in s["kinds"].items():
        out[f"skills/{kind}/new"] = {k: row[k] for k in KEEP if k in row}
        out[f"skills/{kind}/form"] = {k: row["format_cal"][k] for k in KEEP if k in row["format_cal"]}
    r = rulelab.exam(checkpoint, tokenizer, n, device=device, start=start)
    for part, row in r["kinds"].items():
        out[f"rulelab/{part}"] = {k: row[k] for k in KEEP if k in row}
    if writing:
        out[WRITING] = measure_writing(checkpoint, tokenizer, device=device, sample=sample)
    if think:
        for metric in THINK_METRICS:
            row = measure_think(checkpoint, tokenizer, device=device, sample=sample, metric=metric)
            if row is not None:
                out[metric] = row
    return out


def diagnose(metric: dict, min_items: int = 20) -> dict:
    """Where the errors of one ability concentrate, from the core's own answers: for every feature of the items
    (language, form of the rule, number of people, ...) the error rate with that value against the rest
    (two-proportion z-test), and how sure the core was when it was wrong - confidently wrong points to a wrong
    rule it has learned, unsure to something it has not learned yet."""
    import math

    correct = metric.get("correct") or ""
    feats = metric.get("feat") or []
    margin = metric.get("margin") or []
    n = len(correct)
    out: dict[str, Any] = {"items": n, "errors": correct.count("0"), "patterns": []}
    if not n or len(feats) != n:
        return out
    wrong = [c == "0" for c in correct]
    keys = sorted({k for f in feats for k in f})
    for key in keys:
        values = sorted({str(f.get(key)) for f in feats})
        if len(values) < 2:
            continue
        for v in values:
            ins = [w for w, f in zip(wrong, feats) if str(f.get(key)) == v]
            outs = [w for w, f in zip(wrong, feats) if str(f.get(key)) != v]
            if len(ins) < min_items or len(outs) < min_items:
                continue
            p1, p2 = sum(ins) / len(ins), sum(outs) / len(outs)
            pp = (sum(ins) + sum(outs)) / (len(ins) + len(outs))
            se = math.sqrt(max(1e-12, pp * (1 - pp) * (1 / len(ins) + 1 / len(outs))))
            z = (p1 - p2) / se
            if z >= 2.5:
                out["patterns"].append({"feature": key, "value": v, "error_rate": round(p1, 3), "elsewhere": round(p2, 3),
                                        "items": len(ins), "z": round(z, 2)})
    out["patterns"].sort(key=lambda d: -d["z"])
    if len(margin) == n and out["errors"]:
        right_m = sorted(m for m, w in zip(margin, wrong) if not w)
        typical = right_m[len(right_m) // 2] if right_m else 0.0
        conf_wrong = sum(1 for m, w in zip(margin, wrong) if w and m >= typical)
        out["confidently_wrong"] = round(conf_wrong / out["errors"], 3)      # wrong as surely as it is usually right
    return out


_LOADED: dict[str, tuple[int, int, list[dict]]] = {}


def load(path: Path | None = None) -> list[dict]:
    """Every board ever recorded. 18.11: the file has grown to 537 MB and a waiting step of the director read it ~340
    times (80 minutes of the CPU, the card idle) - it is parsed once and kept while the file is unchanged (its size and
    time; `record` only appends). A new list each call; the rows themselves are shared, read them, do not change them."""
    path = path or BOARD
    if not path.exists():
        return []
    st = path.stat()
    key = str(path.resolve())
    hit = _LOADED.get(key)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return list(hit[2])
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    _LOADED[key] = (st.st_mtime_ns, st.st_size, rows)
    return list(rows)


def record(name: str, checkpoint: str, board: dict, path: Path | None = None, role: str = "champion") -> dict:
    path = path or BOARD
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.time(), "date": time.strftime("%Y-%m-%d %H:%M"), "name": name, "checkpoint": checkpoint,
           "role": role, "board": board}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def board_of(name: str, rows: list[dict] | None = None, role: str = "champion") -> dict | None:
    for r in reversed(rows if rows is not None else load()):
        if r["name"] == name and r.get("role", "champion") == role:
            return r["board"]
    return None


def compare(before: dict, after: dict, alpha: float = 0.05, sample: str = "select", classes=None, wrong=None) -> dict[str, Any]:
    """Item by item on every metric both boards share; Holm over all of them. A significant change confined to the
    items of one right answer is a preference shift (the Creator 23.10): recorded, not counted.
    `classes(metric, n, sample)`: the right answer of every item (default: answer_classes); `wrong(metric, n, sample)`:
    the classes of every item's wrong options (default: option_classes) - a shift towards better whose traps hold counts."""
    from evo.learning.skills import holm, mcnemar

    rows = {}
    for key in sorted(set(before) & set(after)):
        a, b = before[key].get("correct"), after[key].get("correct")
        if not a or not b or len(a) != len(b):
            continue
        rows[key] = {"before": before[key]["accuracy"], "after": after[key]["accuracy"], **mcnemar(a, b)}
    sig = holm({k: r["p"] for k, r in rows.items()}, alpha)
    better, worse, shifts, capped = [], [], {}, {}
    classes = classes or answer_classes
    wrong = wrong or option_classes
    for k, r in rows.items():
        r["significant"] = sig.get(k, False)
        if r["significant"]:
            up = r["only_b"] > r["only_a"]
            if k == WRITING and up and before[k]["accuracy"] >= WRITE_CAP:
                capped[k] = {"before": before[k]["accuracy"], "after": after[k]["accuracy"], "cap": WRITE_CAP}
                continue                     # the Creator 7.11: above the cap more writing is worth nothing
            shift = preference_shift(before[k]["correct"], after[k]["correct"], classes(k, len(before[k]["correct"]), sample), up)
            if shift:
                shifts[k] = shift
                if up:
                    traps = traps_hold(before[k]["correct"], after[k]["correct"], wrong(k, len(before[k]["correct"]), sample), shift["answer"])
                    if traps:
                        shift["traps"] = traps
                    cl = classes(k, len(after[k]["correct"]), sample) or []
                    never = sorted(c for c in set(cl) if cl.count(c) >= 10
                                   and "1" not in "".join(y for y, x in zip(after[k]["correct"], cl) if x == c))
                    if traps and never:
                        shift["never_right_after"] = never     # a trap already lost cannot fall: 23.10 logic-if/form
                    if traps and traps["hold"] and not never:
                        shift["counted"] = True                # the Creator 14.11: a skill, not a preference
                        better.append(k)
                continue
            (better if up else worse).append(k)
    out = {"metrics": rows, "better": better, "worse": worse, "preference_shift": shifts}
    if capped:
        out["capped"] = capped
    return out


# The Creator 12.11 ("áno, schvaľujem"): slow forgetting. Every step is judged against the champion only, so an
# ability can slide by small, never significant steps (rulelab/phrasing 0.76 at v30 -> 0.645 at v55). A challenger
# is also compared with the best champion board of the same measurement (boards since DRIFT_SINCE: the exam's
# scoring changed on 5.11, patch "an answer after a space"): an ability significantly below that best (McNemar, Holm
# over the suite) AND below the current champion counts as worse - it may hold a slide, never deepen it.
DRIFT_SINCE = "2026-11-05 09:30"


def drift(rows: list[dict], champion_board: dict, after: dict, since: str = DRIFT_SINCE, alpha: float = 0.05) -> list[dict]:
    """The abilities the challenger would let slide further below the best champion since `since`."""
    from evo.learning.skills import holm, mcnemar

    best: dict[str, tuple[float, str, str]] = {}
    for r in rows:
        if r.get("role", "champion") != "champion" or str(r.get("date", "")) < since:
            continue
        for k, v in (r.get("board") or {}).items():
            if k != WRITING and v.get("correct") and (k not in best or v["accuracy"] > best[k][0]):
                best[k] = (v["accuracy"], r["name"], v["correct"])
    tests = {}
    for k, v in after.items():
        if k not in best or not v.get("correct") or len(v["correct"]) != len(best[k][2]):
            continue
        tests[k] = mcnemar(best[k][2], v["correct"])
    sig = holm({k: (t["p"] if t["only_a"] > t["only_b"] else 1.0) for k, t in tests.items()}, alpha)
    out = []
    for k, t in tests.items():
        champ = (champion_board.get(k) or {}).get("accuracy")
        if sig.get(k) and t["only_a"] > t["only_b"] and champ is not None and after[k]["accuracy"] < champ:
            out.append({"metric": k, "best": best[k][0], "best_by": best[k][1], "champion": champ,
                        "after": after[k]["accuracy"], "p": round(t["p"], 5)})
    return out


# Patch 208 (the Creator 21.11): the contradiction split by depth - depth 0 the pair contradicts directly (one step),
# depth 3 only through a chain of three rules. REPORTED, NOT JUDGED (a new judge metric needs the Creator's consent);
# the shallow practice comes first until it reaches SHALLOW_GATE, the deep change is judged by McNemar, never by a
# fixed difference (about 128 items: one standard error ~0.045)
SHALLOW, DEEP, SHALLOW_GATE = (0,), (3,), 0.85


def depth_split(entry: dict | None) -> dict[int, dict]:
    """{depth: {right, n, accuracy}} of one thinking metric's board entry (its items' depths and 0/1 answers)."""
    out: dict[int, dict] = {}
    if not entry or not entry.get("correct") or not entry.get("feat"):
        return out
    for c, f in zip(entry["correct"], entry["feat"]):
        d = (f or {}).get("depth")
        if d is None:
            continue
        o = out.setdefault(int(d), {"right": 0, "n": 0})
        o["right"] += c == "1"
        o["n"] += 1
    for o in out.values():
        o["accuracy"] = round(o["right"] / o["n"], 4)
    return out


def _part(entry: dict | None, depths: tuple) -> str:
    return "".join(c for c, f in zip(entry["correct"], entry["feat"]) if (f or {}).get("depth") in depths) \
        if entry and entry.get("correct") and entry.get("feat") else ""


def depth_report(before: dict, after: dict | None = None, metric: str = THINK) -> dict | None:
    """contradiction_shallow / contradiction_deep of one board (and of a challenger against it, McNemar on the same
    items), the stage of the practice (shallow until SHALLOW_GATE) and, once past the gate, whether the deep followed."""
    from evo.learning.skills import mcnemar

    b = (before or {}).get(metric)
    if not b:
        return None
    def acc(entry, depths):
        part = _part(entry, depths)
        return round(part.count("1") / len(part), 4) if part else None
    out = {"metric": metric, "by_depth": depth_split(b),
           "contradiction_shallow": acc(b, SHALLOW), "contradiction_deep": acc(b, DEEP), **steps_rates(b),
           "parts": {d: _part(b, (d,)) for d in range(4)}, "useknutie_po_hlbkach": cut_by_depth(b)}
    a = (after or {}).get(metric)
    if a:
        out["after"] = {"contradiction_shallow": acc(a, SHALLOW), "contradiction_deep": acc(a, DEEP),
                        "by_depth": depth_split(a), **steps_rates(a),
                        "parts": {d: _part(a, (d,)) for d in range(4)}, "useknutie_po_hlbkach": cut_by_depth(a)}
        for key, depths in (("shallow_test", SHALLOW), ("deep_test", DEEP)):
            pb, pa = _part(b, depths), _part(a, depths)
            if pb and len(pb) == len(pa):
                out[key] = mcnemar(pb, pa)
        now = out["after"]
    else:
        now = out
    sh = now.get("contradiction_shallow")
    out["stage"] = "deep" if sh is not None and sh >= SHALLOW_GATE else "shallow"
    if a and out["stage"] == "deep" and "deep_test" in out:
        t = out["deep_test"]
        out["transfer"] = "works" if t["only_b"] > t["only_a"] and t["p"] < 0.05 else "stalls - a problem of transfer, not material"
    return out


def cut_by_depth(entry: dict | None) -> dict | None:
    """Patch 221 (the Creator 23.11): by depth, how often the thinking cap (THINK_CAP) stopped the core before it closed
    its thinking - with a way longer than the cap a weak deep answer may be the cap, not the capacity. Reported only;
    None on boards measured before 221."""
    feats = [f or {} for f in (entry or {}).get("feat") or []]
    if not feats or not any("cut" in f for f in feats):
        return None
    out = {}
    for d in sorted({f.get("depth") for f in feats if f.get("depth") is not None}):
        sub = [f["cut"] for f in feats if f.get("depth") == d and "cut" in f]
        if sub:
            out[d] = round(sum(sub) / len(sub), 4)
    return out


def steps_rates(entry: dict | None, min_depth: int = 2) -> dict:
    """Patch 209, on the items of depth >= min_depth: uspesnost_finalna (the answer), uspesnost_medzikrokov (every
    step stated, none contradicting) and uspesnost_kombinovana (both). Without recorded steps (a board measured before
    209): medzikroky_nedostupne. Reported - the judge does not use it."""
    if not entry or not entry.get("correct") or not entry.get("feat"):
        return {}
    rows = [(c, f) for c, f in zip(entry["correct"], entry["feat"]) if ((f or {}).get("depth") or 0) >= min_depth]
    if not rows:
        return {}
    fin = round(sum(c == "1" for c, _ in rows) / len(rows), 4)
    if not any("steps" in (f or {}) for _, f in rows):
        return {"uspesnost_finalna": fin, "medzikroky_nedostupne": True}
    ok = [bool(f.get("steps")) and f["steps"][1] >= math.ceil(STEPS_OK * f["steps"][0]) and f["steps"][2] == 0 for _, f in rows]
    out = {"uspesnost_finalna": fin, "uspesnost_medzikrokov": round(sum(ok) / len(rows), 4),
           "uspesnost_kombinovana": round(sum(1 for (c, _), k in zip(rows, ok) if c == "1" and k) / len(rows), 4)}
    out.update(steps_detail([f for _, f in rows]))
    by = {}
    for dep in sorted({(f or {}).get("depth") for _, f in rows}):
        sub = [(c, f) for c, f in rows if (f or {}).get("depth") == dep]
        by[dep] = {"finalna": round(sum(c == "1" for c, _ in sub) / len(sub), 4), **steps_detail([f for _, f in sub])}
    out["medzikroky_po_hlbkach"] = by
    return out


def steps_detail(feats: list[dict]) -> dict:
    """Patch 213 (the Creator 22.11): the steps in three grades - all of them right (medzikroky_uspesnost), at least half
    (medzikroky_ciastocne), the first one (medzikroky_zaciatok; None on boards before 213). A better final answer with
    steps that do not grow is a better guess, not a derivation."""
    st = [(f or {}).get("steps") for f in feats]
    st = [x for x in st if x and x[0]]
    if not st:
        return {}
    out = {"medzikroky_uspesnost": round(sum(x[1] >= math.ceil(STEPS_OK * x[0]) and x[2] == 0 for x in st) / len(st), 4),
           "medzikroky_ciastocne": round(sum(x[1] >= x[0] / 2 for x in st) / len(st), 4)}
    firsts = [x[3] for x in st if len(x) > 3]
    out["medzikroky_zaciatok"] = round(sum(firsts) / len(firsts), 4) if len(firsts) == len(st) else None
    return out


def wilson_low(right: int, n: int, z: float = 1.96) -> float:
    if not n:
        return 0.0
    p = right / n
    d = 1 + z * z / n
    return round((p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d, 4)


def gate_report(entry: dict | None) -> dict | None:
    """The gate of the curriculum on one core: by depth the answers, the combined rate with the steps (depth >= 2:
    a right answer counts only with its steps), the lower 95 % bound, and the 0/1 strings (for McNemar later)."""
    if not entry or not entry.get("correct"):
        return None
    out = {}
    for d in range(4):
        rows = [(c, f) for c, f in zip(entry["correct"], entry["feat"]) if (f or {}).get("depth") == d]
        if not rows:
            continue
        def good(c, f):
            if c != "1":
                return False
            st = (f or {}).get("steps")
            return d < 2 or not st or (st[1] >= math.ceil(STEPS_OK * st[0]) and st[2] == 0)
        right = sum(good(c, f) for c, f in rows)
        out[d] = {"n": len(rows), "right": right, "accuracy": round(right / len(rows), 4),
                  "low": wilson_low(right, len(rows)), "final": round(sum(c == "1" for c, _ in rows) / len(rows), 4),
                  "part": "".join("1" if good(c, f) else "0" for c, f in rows), **steps_detail([f for _, f in rows])}
    return out


CEILING = 0.98


def champion_diff(cmp: dict) -> dict:
    """Patch 208: a new champion against the one before, ability by ability - zlepsene (what the judge counted
    better), obetovane (lower, and not plausibly noise: McNemar p < 0.5 with more items lost than won), nezmenene
    (the rest). An ability that was at its ceiling (>= CEILING) and fell is a varovanie_strop. Observation only."""
    better = set(cmp.get("better") or [])
    out = {"zlepsene": {}, "nezmenene": {}, "obetovane": {}, "varovanie_strop": []}
    for k, r in (cmp.get("metrics") or {}).items():
        d = round(r["after"] - r["before"], 4)
        if k in better:
            out["zlepsene"][k] = d
        elif d < 0 and r.get("only_a", 0) > r.get("only_b", 0) and r.get("p", 1.0) < 0.5:
            out["obetovane"][k] = d
        else:
            out["nezmenene"][k] = d
        if r["before"] >= CEILING and d < 0:
            out["varovanie_strop"].append(k)
    return out


def deficits(rows: list[dict], champion: str) -> list[dict]:
    """Where the champion stands below what NOVA once reached (a loss - first) or below the target (a weak spot).
    Losses first (largest first); then weak spots, the half-learned ones before those still at chance (what was
    half learned is the cheapest to finish)."""
    current = board_of(champion, rows)
    if not current:
        return []
    best: dict[str, tuple[float, str]] = {}
    for r in rows:
        if r.get("role", "champion") != "champion":
            continue
        for k, v in r["board"].items():
            if k not in best or v["accuracy"] > best[k][0]:
                best[k] = (v["accuracy"], r["name"])
    out = []
    for k, v in current.items():
        b, who = best.get(k, (v["accuracy"], champion))
        above = (v["accuracy"] - v["chance"]) / max(1e-9, 1 - v["chance"])
        if k == WRITING:                     # its own target and cap (the Creator 7.11), never a 90 % bar
            if b - v["accuracy"] >= 0.05 and who != champion:
                out.append({"metric": k, "kind": "loss", "now": v["accuracy"], "best": b, "best_by": who, "gap": round(b - v["accuracy"], 3)})
            elif v["accuracy"] < WRITE_TARGET:
                goal = WRITE_STAGE if v["accuracy"] < WRITE_STAGE else WRITE_TARGET
                out.append({"metric": k, "kind": "weak", "now": v["accuracy"], "chance": 0.0, "above_chance": round(v["accuracy"], 3),
                            "gap": round(goal - v["accuracy"], 3), "stage": goal})
            elif v["accuracy"] < WRITE_CAP:
                out.append({"metric": k, "kind": "frontier", "now": v["accuracy"], "chance": 0.0, "above_chance": round(v["accuracy"], 3),
                            "gap": round(WRITE_CAP - v["accuracy"], 3)})
            continue
        if b - v["accuracy"] >= 0.05 and who != champion:
            out.append({"metric": k, "kind": "loss", "now": v["accuracy"], "best": b, "best_by": who, "gap": round(b - v["accuracy"], 3)})
        elif kind_of(k) == "mastery" and v["accuracy"] < TARGET:
            out.append({"metric": k, "kind": "weak", "now": v["accuracy"], "chance": v["chance"], "above_chance": round(above, 3),
                        "gap": round(TARGET - v["accuracy"], 3)})
        elif kind_of(k) == "frontier" and v["accuracy"] < 0.99:
            out.append({"metric": k, "kind": "frontier", "now": v["accuracy"], "chance": v["chance"], "above_chance": round(above, 3),
                        "gap": round(1 - v["accuracy"], 3)})
        if out and out[-1]["metric"] == k:
            blind = never_right(k, v)
            if blind:                       # the Creator 23.10: an answer never given right = the skill is not learned
                out[-1]["never_right"] = blind
                out[-1]["not_learned"] = True
    losses = sorted((d for d in out if d["kind"] == "loss"), key=lambda d: -d["gap"])
    weak = sorted((d for d in out if d["kind"] == "weak"), key=lambda d: (d["above_chance"] < 0.1, d["gap"]))
    frontier = sorted((d for d in out if d["kind"] == "frontier"), key=lambda d: d["gap"])
    return losses + weak + frontier


def text(rows: list[dict], champion: str) -> list[str]:
    cur = board_of(champion, rows)
    if not cur:
        return [f"Schopnosti: pre {champion} ešte nezmerané."]
    L = [f"Schopnosti ({champion}, {len(cur)} meraní po 200 úloh):"]
    for k in sorted(cur):
        L.append(f"  {k:28} {cur[k]['accuracy']:.2f} (náhoda {cur[k]['chance']:.2f})")
    d = deficits(rows, champion)
    losses = [x for x in d if x["kind"] == "loss"]
    if losses:
        L.append("ZHORŠENIA (riešim prednostne): " + "; ".join(f"{x['metric']} {x['now']:.2f} (najlepšie {x['best']:.2f}, {x['best_by']})" for x in losses))
    weak = [x for x in d if x["kind"] == "weak"][:5]
    if weak:
        L.append(f"Zvládnuteľné schopnosti pod cieľom {TARGET:.2f}: " + "; ".join(f"{x['metric']} {x['now']:.2f}" for x in weak))
    blind = [x for x in d if x.get("never_right")]
    if blind:
        L.append("NENAUČENÉ (správnu odpoveď nedá nikdy): " + "; ".join(f"{x['metric']} – {', '.join(x['never_right'])}" for x in blind))
    front = [x for x in d if x["kind"] == "frontier"][:5]
    if front:
        L.append("Hranice (cieľ: potvrdené zlepšenie, nie pevná hranica): " + "; ".join(f"{x['metric']} {x['now']:.2f}" for x in front))
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    me = sub.add_parser("measure")
    me.add_argument("checkpoint")
    me.add_argument("--name", required=True)
    me.add_argument("--role", default="champion", choices=["champion", "challenger", "confirm", "replicate"])
    me.add_argument("--tokenizer", default=None)
    me.add_argument("--n", type=int, default=N_ITEMS)
    me.add_argument("--out", default=None, help="also write the board to this file (json)")
    me.add_argument("--sample", default="select", choices=list(SAMPLES))
    me.add_argument("--no-writing", action="store_true", help="leave out the writing ability (WRITING)")
    me.add_argument("--no-think", action="store_true", help="leave out the abilities after thinking (THINK_METRICS)")
    me.add_argument("--only", default=None, help="patch 218: only these metrics (comma list)")
    me.add_argument("--no-record", action="store_true", help="patch 218: do not add the board to the record (the shadow)")
    wr = sub.add_parser("writing", help="only the writing ability, with the texts (to check the checker by hand)")
    wr.add_argument("checkpoint")
    wr.add_argument("--tokenizer", required=True)
    wr.add_argument("--n", type=int, default=WRITE_N)
    wr.add_argument("--sample", default="select", choices=list(WRITE_SEEDS))
    wr.add_argument("--out", required=True)
    ga = sub.add_parser("gate", help="patch 209: the curriculum's own conflict items (never the judge's)")
    ga.add_argument("checkpoint")
    ga.add_argument("--tokenizer", required=True)
    ga.add_argument("--n", type=int, default=GATE_N)
    ga.add_argument("--out", required=True)
    ga.add_argument("--cap", type=int, default=THINK_CAP, help="the thinking budget (a diagnostic only, not the judge's)")
    tr = sub.add_parser("transfer", help="patch 219: thinking on kinds never practised with it (reported, not judged)")
    tr.add_argument("checkpoint")
    tr.add_argument("--tokenizer", required=True)
    tr.add_argument("--n", type=int, default=N_ITEMS)
    tr.add_argument("--out", required=True)
    pr = sub.add_parser("probe", help="patch 224: the probe of a class of errors (its own items, never the judge's)")
    pr.add_argument("checkpoint")
    pr.add_argument("--cls", required=True)
    pr.add_argument("--tokenizer", required=True)
    pr.add_argument("--policy", default=None, help="the run's sealed policy (json file)")
    pr.add_argument("--out", required=True)
    pr.add_argument("--no-lamps", action="store_true", help="patch 233: without the reading from the lamps beside it")
    la = sub.add_parser("lamps", help="patch 233: the reading from the lamps on its fresh sets (reported, deciding nothing)")
    la.add_argument("checkpoint")
    la.add_argument("--tokenizer", required=True)
    la.add_argument("--out", required=True)
    sh = sub.add_parser("show")
    sh.add_argument("--champion", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "measure":
        tok = args.tokenizer
        if tok is None:
            st = json.loads(Path("evo/engine/evo_state.json").read_text(encoding="utf-8"))
            tok = str(Path(st["best_known"]["dataset"]) / "tokenizer.json")
        b = measure(args.checkpoint, tok, args.n, sample=args.sample, writing=not args.no_writing, think=not args.no_think,
                    only=[m for m in args.only.split(",") if m] if args.only else None)
        if not args.no_record:
            record(args.name, args.checkpoint, b, role=args.role if args.sample == "select" else args.sample)
        if args.out:
            Path(args.out).write_text(json.dumps(b), encoding="utf-8")
        print(json.dumps({k: v["accuracy"] for k, v in b.items()}, ensure_ascii=False))
    elif args.cmd == "transfer":
        r = measure_transfer(args.checkpoint, args.tokenizer, args.n)
        Path(args.out).write_text(json.dumps(r), encoding="utf-8")
        print(json.dumps({k: (v["direct"], v["think"]) for k, v in r.items()}))
    elif args.cmd == "probe":
        from evo.engine import classes
        pol = json.loads(Path(args.policy).read_text(encoding="utf-8")) if args.policy else None
        r = classes.measure_probe(args.checkpoint, args.tokenizer, args.cls, pol)
        Path(args.out).write_text(json.dumps(r), encoding="utf-8")
        print(json.dumps({k: (v["accuracy"], v["cut"]) for k, v in r.items()}))
        if not args.no_lamps:                           # patch 233: the reading from the lamps, beside it, deciding nothing
            lam = classes.measure_lamps(args.checkpoint, args.tokenizer)
            Path(str(args.out) + ".lamps.json").write_text(json.dumps(lam), encoding="utf-8")
    elif args.cmd == "lamps":
        from evo.engine import classes
        lam = classes.measure_lamps(args.checkpoint, args.tokenizer)
        Path(args.out).write_text(json.dumps(lam), encoding="utf-8")
        print(json.dumps({k: {x: v.get(x) for x in ("sonda", "hybrid", "lampa_odpovedala", "lampa_sedi", "lampa_mlcala")}
                          for k, v in lam.items()}))
    elif args.cmd == "gate":
        e = measure_gate(args.checkpoint, args.tokenizer, args.n, cap=args.cap)
        Path(args.out).write_text(json.dumps(e), encoding="utf-8")
        print(json.dumps({d: v["accuracy"] for d, v in (gate_report(e) or {}).items()}))
    elif args.cmd == "writing":
        t0 = time.time()
        r = measure_writing(args.checkpoint, args.tokenizer, args.n, sample=args.sample, keep_texts=True)
        Path(args.out).write_text(json.dumps({**r, "seconds": round(time.time() - t0, 1)}, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"accuracy": r["accuracy"], "valid": sum(f["valid"] for f in r["feat"]) / max(1, len(r["feat"])),
                          "trivial": sum(f["trivial"] for f in r["feat"]) / max(1, len(r["feat"])),
                          "seconds": round(time.time() - t0, 1)}))
    else:
        champ = args.champion
        if champ is None:
            champ = json.loads(Path("evo/director/state.json").read_text(encoding="utf-8"))["champion"]["name"]
        print("\n".join(text(load(), champ)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
