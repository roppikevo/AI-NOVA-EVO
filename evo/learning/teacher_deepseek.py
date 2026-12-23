"""
The DeepSeek teacher in NOVA's own cycle (the Creator 22.10: NOVA uses chat.deepseek.com through its learning browser,
under the project's own Google account, so the Creator can read every question in that account's history).

Two uses - both always recorded as the TEACHER's work, evaluated apart, never passed off as the core's own:

  propose   for a diagnosed weakness the teacher gets the same evidence the core gets (accuracy, where the errors
            concentrate, how sure the core was when wrong, what was tried and failed) and picks the likeliest cause
            among the ways that may still be tested. Its reason and a short explanation of the rule are kept with the
            proposal. The director lets the programmed rules, the core and the teacher take turns (A/B/C), so the
            problem register shows whose proposals are supported and how much they gain per hour.

  tasks     the teacher writes practice tasks of the kind the core gets wrong (chains of if-then rules about lamps),
            shown examples from the DIAGNOSTIC sample (items 400-999, never the reserved 0-399 or the replicate
            1000-1199). Every line goes through the same external checker as the core's own tasks (logic2.check):
            well formed, consistent, about the lamps it names, not a reserved item or a copy of an example - and
            the answer is worked out by the solver, never taken from the teacher.

`ask(question, purpose)` is any function returning the answer text: nova.deepseek_web.ask_once on the server (one
question at a time, rate limits, every question and answer logged in data/teacher_deepseek/qa.jsonl), a fake in tests.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Callable

from evo.engine.initiative import CAUSES
from evo.learning import logic2, selfwrite, skills

AUTHOR = "teacher-deepseek"
HELP = "učiteľ DeepSeek (web, projektové Google konto) – návrh/úlohy učiteľa, nie jadra; otázka aj odpoveď v data/teacher_deepseek/qa.jsonl"

WAYS = {   # what each way of practising does (drive.STRATEGIES), in the teacher's words
    "practice": "viac cvičení presne tohto druhu",
    "longer": "tie isté cvičenia, ale oveľa dlhší tréning",
    "gentle": "jemnejšie učenie s opakovaním starších schopností (nové učenie vytláča staré)",
    "focus-errors": "cvičenia mierené presne na vzorec, v ktorom sa chyby sústreďujú",
    "package": "cvičenie, pri ktorom sa učí len malá časť jadra (nízkohodnostné balíčky), zvyšok ostáva - text sa neposúva",
    "intense": "dlhé sústredené cvičenie (70 % dávky) bez textov učiteľov, potom zmiešanie váh so šampiónom, aby text neutrpel",
}

DIAG_START, DIAG_N = 400, 600          # the diagnostic sample (as in selfwrite)
REPLICATE = (1000, 200)                # the replicate sample the judge uses (evo.engine.abilities.SAMPLES)

Ask = Callable[[str, str], str]


# ------------------------------------------------------------------ 1. a proposal for a weakness

def propose_question(problem: dict, diag: dict, allowed: list[str]) -> str:
    last = problem.get("last", {})
    acc = last.get("accuracy", 0.0)
    pat = (diag.get("patterns") or [None])[0]
    pat_txt = (f"Najviac chýb robí pri {pat['feature']} = {pat['value']} ({pat['error_rate']:.0%} chýb, inde {pat['elsewhere']:.0%})."
               if pat else "Chyby nemajú jasný vzorec.")
    conf = diag.get("confidently_wrong")
    conf_txt = (f" Pri {conf:.0%} chýb si bola rovnako istá ako pri správnych odpovediach (možno sa naučila zlé pravidlo)."
                if conf is not None else "")
    tried = ", ".join(problem.get("tried", [])) or "nič"
    failed = "; ".join(f"{f['strategy']} (zmena {f.get('gain')})" for f in problem.get("failed_hypotheses", [])[-3:]) or "nič"
    options = "\n".join(f"- {k}: príčina „{CAUSES[k][0]}“ → skúsiť {WAYS[k]}" for k in allowed if k in CAUSES)
    return (
        "Si učiteľ malého jazykového modelu NOVA (desiatky miliónov parametrov, trénovaný od nuly). NOVA sa zlepšuje sama "
        "a pýta sa ťa na radu k svojej slabine.\n"
        f"Schopnosť: {problem['description']}. Presnosť teraz: {acc:.0%} (cieľ 90 %). {pat_txt}{conf_txt}\n"
        f"Už vyskúšané spôsoby: {tried}. Nevyšli: {failed}.\n"
        f"Ktorá príčina je najpravdepodobnejšia? Vyber JEDNU z týchto možností (kľúč):\n{options}\n"
        'Odpovedz iba jedným riadkom JSON, nič iné: {"cause": "<kľúč>", "why": "<jedna veta prečo>", '
        '"rule": "<najviac 3 vety: ako sa takéto úlohy správne riešia>"}'
    )


def parse_proposal(answer: str, allowed: list[str]) -> dict | None:
    """The teacher's JSON -> {"cause", "why", "rule"}; None if it named no cause that may still be tested."""
    for m in re.finditer(r"\{[^{}]*\}", answer or "", re.S):
        try:
            d = json.loads(m.group(0))
        except (ValueError, json.JSONDecodeError):
            continue
        cause = str(d.get("cause", "")).strip()
        if cause in allowed and cause in CAUSES:
            return {"cause": cause, "why": str(d.get("why", ""))[:300], "rule": str(d.get("rule", ""))[:600]}
    return None


def propose(ask: Ask, problem: dict, diag: dict, allowed: list[str]) -> dict:
    """The teacher's choice of the cause (and the way that tests it). Raises if it cannot be had."""
    opts = [a for a in allowed if a in CAUSES]
    if not opts:
        raise ValueError("no cause left to test")
    q = propose_question(problem, diag, opts)
    answer = ask(q, f"návrh príčiny: {problem.get('description', '')}")
    got = parse_proposal(answer, opts)
    if got is None:
        raise ValueError(f"the teacher named no allowed cause: {answer[:200]!r}")
    return {**got, "author": AUTHOR}


# ------------------------------------------------------------------ 2. practice tasks written by the teacher

FORMAT = {
    "sk": ("Napíš {k} nových cvičných úloh rovnakého druhu ako ukážky nižšie (NOVA ich rieši zle).\n"
           "Formát je prísny, úlohy kontroluje program:\n"
           "- každá úloha na jednom riadku, bez číslovania, bez odpovede a bez vysvetlenia\n"
           "- iba vety tvaru „Ak lampa X svieti, lampa Y nesvieti.“ (pravidlo), „Lampa X svieti.“ (fakt) a na konci "
           "jedna otázka „Svieti lampa X?“ (vždy presne takto, nikdy „Nesvieti lampa X?“)\n"
           "- lampy sú veľké písmená A–P; 2 až 4 pravidlá v reťazi, môžu byť aj rušivé pravidlá o iných lampách\n"
           "- striedaj úlohy, kde odpoveď je áno, nie aj nedá sa určiť (aj usudzovanie späť cez reťaz)\n"
           "Ukážky:\n{ex}"),
    "en": ("Write {k} new practice tasks of the same kind as the examples below (NOVA gets them wrong).\n"
           "The format is strict, a program checks the tasks:\n"
           "- one task per line, no numbering, no answer, no explanation\n"
           "- only sentences of the form “If lamp X is on, lamp Y is off.” (rule), “Lamp X is on.” (fact) and at the end "
           "one question “Is lamp X on?” (always exactly so, never “Is lamp X off?”)\n"
           "- lamps are capital letters A-P; 2 to 4 rules in a chain, distracting rules about other lamps allowed\n"
           "- mix tasks whose answer is yes, no and cannot tell (also reasoning backwards through the chain)\n"
           "Examples:\n{ex}"),
}


def tasks_prompt(examples: list[dict], lang: str, k: int) -> str:
    return FORMAT[lang].format(k=k, ex="\n".join(e["prompt"] for e in examples))


def _clean(line: str) -> str:
    line = re.sub(r"^\s*(\d+\s*[.)]|[-*•])\s*", "", line).strip()
    return line.strip("`\"„“” ").strip()


def avoid_texts() -> set[str]:
    """Reserved exam items and the replicate sample: never practised on."""
    out = selfwrite.reserved_texts("chain")
    out |= {" ".join(it["prompt"].split()) for it in skills.exam_items("chain", REPLICATE[1], start=REPLICATE[0])}
    return out


def examples_pool(pattern: dict | None = None) -> list[dict]:
    items = skills.exam_items("chain", DIAG_N, start=DIAG_START)
    if pattern:
        hit = [it for it in items if str((it.get("feat") or {}).get(pattern.get("feature"))) == str(pattern.get("value"))]
        if len(hit) >= 8:
            return hit
    return items


def write_tasks(ask: Ask, n: int, max_requests: int, pattern: dict | None = None, seed: int = 0,
                per_request: int = 15, k_examples: int = 4, own_below: float = 0.8, balance: bool = True) -> dict:
    """Ask the teacher for up to n checked tasks. Returns the kept ones, the yield and the origin of every line."""
    rng = random.Random(seed)
    pool = examples_pool(pattern)
    avoid = avoid_texts()
    kept, log, seen = [], [], set()
    counts: dict[str, int] = {}
    quota = -(-n * 2 // 5) if balance else n             # no answer more than 40 % of the tasks (as for the core's own)
    requests = lines = errors = 0
    while len(kept) < n and requests < max_requests:
        requests += 1
        lang = "sk" if requests % 2 else "en"
        ex = rng.sample([i for i in pool if i["lang"] == lang] or pool, k_examples)
        try:
            answer = ask(tasks_prompt(ex, lang, per_request), "cvičné úlohy: reťaze pravidiel")
        except Exception as exc:  # noqa: BLE001 - the browser, the site, the limits: stop after two in a row
            errors += 1
            log.append({"request": requests, "error": f"{type(exc).__name__}: {exc}"[:200]})
            if errors >= 2:
                break
            continue
        errors = 0
        ex_norm = {" ".join(e["prompt"].split()) for e in ex}
        for raw in (answer or "").splitlines():
            text = _clean(raw)
            if not text:
                continue
            lines += 1
            c = logic2.check(text, avoid=avoid | ex_norm | seen)
            sim = selfwrite.similarity(text, ex)
            rec = {"request": requests, "lang": lang, "text": text[:300], "examples": [e["seed"] for e in ex],
                   "accepted": c is not None, "similarity": round(sim, 3), "author": AUTHOR}
            if c is not None and counts.get(c["answer"], 0) >= quota:
                rec["over_quota"] = c["answer"]
                c = None
            if c is not None:
                seen.add(c["prompt"])
                counts[c["answer"]] = counts.get(c["answer"], 0) + 1
                c.update(similarity=round(sim, 3), own=sim < own_below, examples=rec["examples"], author=AUTHOR, help=HELP)
                kept.append(c)
                if len(kept) >= n:
                    log.append(rec)
                    break
            log.append(rec)
    own = sum(1 for c in kept if c["own"])
    return {"kept": kept, "requests": requests, "lines": lines, "yield": round(len(kept) / max(lines, 1), 4),
            "own_share": round(own / max(len(kept), 1), 3), "answers": counts, "log": log}


def to_material(kept: list[dict], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "material.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps({"lang": c["struct"]["lang"], "prompt": c["prompt"], "text": c["answer_text"],
                                "source": AUTHOR, "topic": "chain", "author": c["author"], "own": c["own"]},
                               ensure_ascii=False) + "\n")
    return p


def write_and_save(ask: Ask, out: Path, n: int, max_requests: int, pattern: dict | None = None, seed: int = 0) -> dict:
    """write_tasks + material.jsonl, origin.jsonl and summary.json in `out`; the summary (without the tasks)."""
    out = Path(out)
    r = write_tasks(ask, n, max_requests, pattern=pattern, seed=seed)
    to_material(r["kept"], out)
    (out / "origin.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in r["log"]) + "\n", encoding="utf-8")
    summary = {k: v for k, v in r.items() if k not in ("kept", "log")}
    summary.update(kept=len(r["kept"]), author=AUTHOR, pattern=pattern)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


# ------------------------------------------------------------------ 3. a new hypothesis when the director has none

# the knobs a hypothesis may turn, and their safe ranges (the same as the director's own variations, mutate_recipe)
HYP_RANGES = {"lr": (5e-6, 2e-4), "steps": (2000, 12000), "web": (0.5, 0.98), "code": (0.01, 0.4)}


def hypothesis_question(context: dict, bases: list[str]) -> str:
    """11.11 (the Creator): in English - asked in Slovak, the teachers spent their tokens deciding which language to
    answer in, and some wrote parts in Chinese. The answer must be English JSON only."""
    rows = "\n".join(
        f"- {a['recipe']}: text {a.get('gain'):+.2f} %, abilities worse: {', '.join(a.get('worse') or []) or 'none'}"
        f"; better: {', '.join(a.get('better') or []) or 'none'}" if isinstance(a.get("gain"), (int, float)) else
        f"- {a['recipe']}: {a.get('note') or 'not judged'}" for a in context.get("attempts", []))
    weak = "\n".join(f"- {d['metric']}: {d['now']:.2f}" + (f" (NEVER answers right: {', '.join(d['never_right'])})"
                                                            if d.get("never_right") else "")
                     for d in context.get("deficits", [])[:8])
    lo, hi = HYP_RANGES["lr"], HYP_RANGES["steps"]
    avoid = "\n".join(f"- {knobs_text(x)}" + (f" | cause: {x['cause']}" if x.get("cause") else "")
                       + (f" | {x['result']}" if x.get("result") else "") for x in context.get("avoid", [])[:24])
    return (
        "You advise NOVA, a small language model (88M parameters, recurrent core) that learns by itself. Its director "
        "has tried every known recipe on the current champion and none passed the judge. The judge accepts a new model "
        "only if the text improves by at least 0.3 % (confirmed on the vault) and NO ability gets significantly worse; "
        "or if an ability gets significantly better and the text gets worse by at most 1 %. Every training already "
        "learns with the champion as its teacher (a memory anchor). The core can think before it answers "
        "(<think> ... </think>); abilities ending in /think or /chain-think are measured after its own thinking, and "
        "recipes whose material has the solver's way written out in thinking (conflict-think, think-logic, think-chain) "
        "teach it: such a "
        "recipe needs 2000-4000 steps, not more.\n\n"
        f"Last attempts:\n{rows or '- none'}\n\nWeak abilities of the champion:\n{weak or '- none'}\n\n"
        "Hypotheses already waiting in the queue or already failed on this champion (with their cause and result):\n"
        f"{avoid or '- none'}\n\n"
        "Propose ONE new hypothesis. It must differ CLEARLY from every one listed above: another base recipe, or at "
        "least two settings changed a lot (lr x2.5 or more, steps x1.75 or more, web by 0.10 or more, code by 0.07 or "
        "more) AND a different cause. A hypothesis that only nudges numbers is refused. Do not just tune numbers: "
        "reason from the evidence (which abilities fail, what the failed attempts did to them, which causes were "
        "already refuted) to a CAUSE of the weakness - a mechanism (e.g. the material teaches the shallow case and not "
        "the deep one; other training wears the ability away; the steps are too few for the way to settle) - and "
        "choose the training that tests exactly that cause. One main change, so that the result shows whether the "
        "cause was right. The kind of the cause is one of: "
        + "; ".join(f"{k} ({v})" for k, v in CAUSE_KINDS.items()) + ". "
        "The refutation must be checkable by a machine: the ability (one of the measured ones: "
        f"{', '.join(context.get('metrics') or []) or 'skills/...'}) that must rise by at least min_gain (0-0.5, as a "
        "share: 0.05 = 5 points) - if it does not, your cause is wrong - and, if you expect a risk, the ability that "
        "must not fall by more than max_drop. "
        f"Choose the base from: {', '.join(bases)}. Set: lr ({lo[0]:g}-{lo[1]:g}), steps ({hi[0]}-{hi[1]}), "
        f"web = share of web text in a batch ({HYP_RANGES['web'][0]}-{HYP_RANGES['web'][1]}), code = share of code "
        f"({HYP_RANGES['code'][0]}-{HYP_RANGES['code'][1]}).\n"
        "Think briefly. Answer in English only, never in Chinese or any other language, with exactly one JSON object "
        'and nothing else: {"base": "...", "lr": 0.00003, "steps": 6000, "web": 0.9, "code": 0.05, '
        '"cause": "why the core fails now (the mechanism)", "cause_kind": "one kind from the list", '
        '"change": "the one main change against what was tried", "metric": "the ability that must get better", '
        '"refute": {"metric": "skills/...", "min_gain": 0.05, "guard": "skills/... or empty", "max_drop": 0.02}, '
        '"why": "why it should pass the judge", "expect": "what gets better and what must not get worse"}')


def _clamp(v, lo, hi):
    return min(hi, max(lo, v))


# 11.11 (the Creator): the hypotheses too must come without Chinese - a JSON whose words have CJK characters is refused
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
NO_CHINESE = ("Your previous answer contained Chinese characters. Answer again in English only, without a single "
              "Chinese character, with exactly one JSON object and nothing else.")


def parse_hypothesis(answer: str, bases: list[str]) -> dict | None:
    """The teacher's JSON -> a hypothesis with every knob inside its safe range; None if there is none."""
    for raw, d in json_objects(answer or ""):
        if CJK.search(raw) or CJK.search(json.dumps(d, ensure_ascii=False)):     # escaped \uXXXX too
            continue
        try:
            base = str(d.get("base", "")).strip()
            if base not in bases:
                continue
            return {"base": base,
                    "lr": _clamp(float(d["lr"]), *HYP_RANGES["lr"]),
                    "steps": int(round(_clamp(float(d["steps"]), *HYP_RANGES["steps"]), -2)),
                    "web": round(_clamp(float(d["web"]), *HYP_RANGES["web"]), 2),
                    "code": round(_clamp(float(d["code"]), *HYP_RANGES["code"]), 3),
                    "why": str(d.get("why", ""))[:400], "expect": str(d.get("expect", ""))[:300],
                    **{k: str(d.get(k) or "").strip()[:300] for k in HYP_EXPLAIN + ("cause_kind", "refuted_if")},
                    "refute": d.get("refute") if isinstance(d.get("refute"), dict) else None}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def json_objects(text: str):
    """Every JSON object in a text (nested ones too: 21.11 the refutation is an object inside the hypothesis), as
    (its raw text, the dict); the outermost first."""
    dec, i = json.JSONDecoder(), 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return
        try:
            d, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(d, dict):
            yield text[i:end], d
        i = end if isinstance(d, dict) and "base" in d else i + 1


def hypothesize(ask: Ask, context: dict, bases: list[str]) -> dict:
    """A new training to try when the director has no hypothesis left. Raises if the teacher gives none.
    21.11 (the Creator): it must explain itself (cause, change, metric, refuted_if) and differ clearly from every
    hypothesis queued or failed on this champion - one more question saying why it was refused, then the next teacher."""
    if not bases:
        raise ValueError("no recipe to build on")
    question = hypothesis_question(context, bases)
    answer = ask(question, "nová hypotéza: riaditeľ nemá čo skúsiť")
    got = parse_hypothesis(answer, bases)
    if got is None and CJK.search(answer or ""):            # one more chance, reminded to keep to English
        answer = ask(question + "\n\n" + NO_CHINESE, "nová hypotéza: znova, bez čínštiny")
        got = parse_hypothesis(answer, bases)
        if got is None and CJK.search(answer or ""):
            raise ValueError("the teacher answered in Chinese twice")
    if got is None:
        raise ValueError(f"the teacher gave no usable hypothesis: {answer[:200]!r}")
    metrics = context.get("metrics") or []
    why_not = hypothesis_refusal(got, context.get("avoid", []), metrics)
    context.setdefault("_scores", []).append({"quality": quality(got, metrics), "refused": why_not})
    if why_not:
        answer = ask(question + f"\n\nYour previous proposal was REFUSED: {why_not}. Propose a clearly different "
                     "hypothesis, with every field filled in.", "nová hypotéza: znova, odlišnejšia")
        got = parse_hypothesis(answer, bases)
        if got is None:
            raise ValueError(f"the teacher gave no usable hypothesis after a refusal: {answer[:200]!r}")
        why_not = hypothesis_refusal(got, context.get("avoid", []), metrics)
        context["_scores"].append({"quality": quality(got, metrics), "refused": why_not})
        if why_not:
            raise ValueError(f"the teacher's hypothesis was refused twice: {why_not}")
    return {**got, "author": AUTHOR}


# 21.11 (the Creator): "pri pýtaní hypotéz zadávať prompt, ktorý vyžaduje oveľa komplikovanejšie hypotézy; zakaždým
# nová hypotéza sa musí výrazne líšiť od tej pred tým" - a hypothesis explains itself, and only nudging numbers of a
# hypothesis already queued or failed is refused
HYP_EXPLAIN = ("cause", "change", "metric")        # patch 208: refuted_if became the checkable refute
HYP_FAR = {"lr": 2.5, "steps": 1.75, "web": 0.10, "code": 0.07}       # a setting changed "a lot"


def family(base: str) -> str:
    return str(base or "").split("~")[0]


def knobs_text(x: dict) -> str:
    return (f"{x.get('base')}: lr {x.get('lr', 0):g}, steps {x.get('steps')}, web {x.get('web')}, "
            f"code {x.get('code')}")


def far_settings(a: dict, b: dict) -> int:
    """How many settings of two hypotheses differ a lot."""
    n = 0
    for k in ("lr", "steps"):
        try:
            x, y = float(a[k]), float(b[k])
            n += x > 0 and y > 0 and max(x, y) / min(x, y) >= HYP_FAR[k] - 1e-9
        except (KeyError, TypeError, ValueError):
            pass
    for k in ("web", "code"):
        try:
            n += abs(float(a[k]) - float(b[k])) >= HYP_FAR[k] - 1e-9
        except (KeyError, TypeError, ValueError):
            pass
    return n


def too_close(h: dict, avoid: list[dict]) -> str | None:
    """The first hypothesis of `avoid` this one only nudges (same base family, fewer than two settings far): its text."""
    for x in avoid:
        if family(x.get("base")) == family(h.get("base")) and far_settings(h, x) < 2:
            return knobs_text(x)
    return None


# 21.11 (patch 208, the Creator's design): the kind of the cause from a fixed list - "the mechanism changed" is a
# changed kind, not differently worded prose
CAUSE_KINDS = {
    "shallow_material": "the material teaches the shallow or short case, not the deep or long one",
    "forgetting": "other training wears the ability away",
    "too_few_steps": "too few steps for the way to settle",
    "lr_too_high": "the learning rate is too high, it overwrites what was learned",
    "lr_too_low": "the learning rate is too low, nothing moves",
    "format_dependence": "the core depends on the form of the question",
    "missing_step": "an intermediate step of the reasoning is missing in its thinking",
    "mix": "the mix of web text, code and skills crowds the ability out",
    "interference": "two abilities trained together pull against each other",
}


def refute_problem(r, metrics: list[str]) -> str | None:
    """Why a refutation cannot be checked by a machine (None: it can)."""
    if not isinstance(r, dict):
        return "the refutation is not an object with metric and min_gain"
    m = str(r.get("metric") or "").strip()
    if not m or (metrics and m not in metrics) or (not metrics and not m.startswith("skills/")):
        return f"the refutation names no measured ability ({m or 'none'})"
    try:
        g = float(r.get("min_gain"))
    except (TypeError, ValueError):
        return "the refutation has no number min_gain"
    if not 0 < g <= 0.5:
        return f"min_gain {g} is outside 0-0.5"
    guard = str(r.get("guard") or "").strip()
    if guard:
        if (metrics and guard not in metrics) or (not metrics and not guard.startswith("skills/")):
            return f"the guard names no measured ability ({guard})"
        try:
            d = float(r.get("max_drop"))
        except (TypeError, ValueError):
            return "the guard has no number max_drop"
        if not 0 <= d <= 0.2:
            return f"max_drop {d} is outside 0-0.2"
    return None


def checkable_refute(r: dict) -> dict:
    out = {"metric": str(r["metric"]).strip(), "min_gain": float(r["min_gain"])}
    if str(r.get("guard") or "").strip():
        out.update({"guard": str(r["guard"]).strip(), "max_drop": float(r["max_drop"])})
    return out


def quality(h: dict, metrics: list[str]) -> int:
    """0-3 from the structure (patch 208): 0 no cause or a tautology (it only names the ability), 1 a cause without a
    kind from the list, 2 a kind but a refutation no machine can check, 3 a kind and a checkable refutation."""
    cause = str(h.get("cause") or "").strip().lower()
    words = re.findall(r"[a-z]+", cause)
    named = set(re.findall(r"[a-z]+", str(h.get("metric") or "").lower())) | {"skills", "think", "ability", "weak", "low"}
    if len(words) < 4 or set(words) <= named:
        return 0
    if h.get("cause_kind") not in CAUSE_KINDS:
        return 1
    return 2 if refute_problem(h.get("refute"), metrics) else 3


def hypothesis_refusal(h: dict, avoid: list[dict], metrics: list[str] | None = None) -> str | None:
    missing = [k for k in HYP_EXPLAIN if not str(h.get(k) or "").strip()]
    if missing:
        return f"it does not say {', '.join(missing)}"
    if h.get("cause_kind") not in CAUSE_KINDS:
        return f"its cause_kind {h.get('cause_kind') or 'is missing'} (one of: {', '.join(CAUSE_KINDS)})"
    bad = refute_problem(h.get("refute"), metrics or [])
    if bad:
        return f"neoveritelna_vyvracajuca_podmienka: {bad}"
    h["refute"] = checkable_refute(h["refute"])
    close = too_close(h, avoid)
    if close:
        return f"it only nudges the numbers of a hypothesis already queued or failed ({close})"
    return None
