"""Patch 224 (the Creator 25.11 19:02-19:08): a RUN of classes of errors under a policy sealed before it starts.

    "Jednotka učenia je trieda chyby, nie názov metriky." 23.-25.11: the curriculum practised the whole conflict/think -
    depth 0 went 80 -> 83-90 of 111 while depth 1 fell 71 -> 59 of 137; the judge sees only the sum.
    "Mechanizmus sa zapečatí skôr, než sa zväčší jadro. Na veľkom behu sa už nesmie meniť pravidlo, len sa prehráva."

The policy (POLICY) is copied into the run when it starts, with its fingerprint, and is never reopened during the run:
the classes, their order, the anchors, the budget, the recipes, what a teacher may propose. The judge is unchanged.

  1. The entrance exam (the probe of the champion) sorts the errors into classes. One class is open: the first in the
     order that does not hold, all lighter ones holding ("holds" = the lower 95 % bound of its probe >= policy["hold"]).
  2. The material: the champion's errors of that class (like them: language, number of observations) and traps
     against a shift to "not" (the contradicted observation and the start of the chain half "on", half "off"). No
     lighter neighbour, no depth-0 conflict rows; the replay of the other thinking kinds and of text stays.
  3. The probe before the judge, on items of its own (the gate's seeds, never the judge's): the class, its lighter
     neighbour, depth 0, deduction after thinking, recall/form. The class moved and every anchor held -> the judge.
     An anchor fell -> the attempt is thrown away (no judge). Nothing moved -> counted in the class's budget.
  4. The judge accepts -> the class closes; probation; the next class only after it. The judge refuses -> the
     recipe is retired (the next recipe of the policy, if any). The judge's rules never change for it.
  5. No class open -> the run ends: a ceiling or a block, not a gap for a new idea.
Budget of a class: BUDGET["thrown_in_a_row"] thrown away in a row, or BUDGET["no_move"] without a move -> blocked, the
run pauses. A crash of an attempt: one technical repeat, never counted as evidence about the class.

Two registers (evo/director/register_core.jsonl, register_mechanism.jsonl): the errors of the open class (the
material comes from them) and the recipes with why they ended (anchor fell, class did not move, judge refused and why,
a teacher's hypothesis outside the class). A recipe whose anchor fell is marked never to be run on the large core.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path

POLICY = {
    "version": "224-1",
    "order": ["d0", "d1", "d2", "d3", "start-off", "recall-form"],
    "names": {"d0": "hĺbka 0 (priamy rozpor)", "d1": "hĺbka 1 s jednou zmenou stavu", "d2": "hĺbka 2", "d3": "hĺbka 3",
              "start-off": "štart zo „nesvieti“ (hĺbka 1-3)", "start-on": "štart zo „svieti“ (hĺbka 1-3)",
              "recall-form": "recall/form (väzba v novej forme)"},
    "neighbour": {"d0": None, "d1": "d0", "d2": "d1", "d3": "d2", "start-off": "start-on", "recall-form": None},
    "material": {"d0": True, "d1": True, "d2": True, "d3": True, "start-off": True, "recall-form": False},
    "definitions": {
        "d0": "hĺbka 0: priamy rozpor dvoch pozorovaní",
        "d1": "hĺbka 1 s práve jednou zmenou stavu (svieti -> nesvieti alebo nesvieti -> svieti), oba smery; "
              "nie hĺbka 1 bez zmeny stavu (cena reťazenia, iná chyba) ani dlhšia reťaz",
        "d2": "hĺbka 2 (celá)", "d3": "hĺbka 3 (celá)",
        "start-off": "hĺbka 1-3 so štartom reťaze zo „nesvieti“", "start-on": "hĺbka 1-3 so štartom zo „svieti“",
        "holds": "dolná 95 % hranica (Wilson) presnosti na 200 úlohách brány >= hold, nie bodový odhad",
        "anchor_fell": "dolná hranica kotvy (alebo suseda) klesne pod hold, alebo pokles voči vstupnej skúške je väčší "
                       "ako anchor_noise; menší pokles je šum a kotvu nezhodí",
        "moved": "trieda významne lepšia ako vo vstupnej skúške (McNemar jednostranne, p < p)",
        "recipes": "najprv prvý recept; ďalší až keď predchádzajúci zhodí kotvu, nič neposunie alebo ho sudca odmietne",
    },
    "anchors": ["d0", "deduction", "recall-form"],     # + the text: the judge's own rule (at most 1 % worse)
    "hold": 0.50,                                      # a class holds: lower 95 % bound of its probe >= 0.50 (chance 0.25)
    "anchor_noise": 0.03,                              # the noise of 200 gate items (the Creator 25.11: about three points)
    "p": 0.05,
    "budget": {"thrown_in_a_row": 2, "no_move": 3},
    "recipes": [{"id": "zaklad", "lr": "1e-4", "steps": 4000, "rows": 6000},
                {"id": "jemny", "lr": "5e-5", "steps": 4000, "rows": 6000}],
    "teacher": "len hypotéza, ktorá menuje otvorenú triedu a kotvu, ktorú môže zraniť; na veľkom behu vypnutý",
    "probe_n": 200,
    "crash_repeats": 1,
}
# The Creator 26.11 15:30 - the second run: the base recipe showed that pure depth 1 overwrites its neighbour (d0
# 0.675 -> 0.585 with lr 1e-4 and again with 5e-5); another learning rate would repeat it - the MIX changes.
POLICY_2 = json.loads(json.dumps(POLICY))
POLICY_2.update({
    "version": "224-2",
    "recipes": [{"id": "mix", "lr": "5e-5", "steps": 4000, "rows": 6000, "neighbour_share": 0.2, "probe_at": [1000, 2000]}],
    "budget": {"thrown_in_a_row": 1, "no_move": 1},
    "hold_only_if_held": True,
})
POLICY_2["definitions"] = {**POLICY["definitions"],
    "anchor_fell": "pokles voči vstupnej skúške väčší ako anchor_noise; alebo dolná hranica pod hold - to len pri kotve, "
                   "ktorá na vstupe držala (recall/form 0,33 padne len poklesom)",
    "recipes": "jediný recept mix; sonda po 1000, 2000 a 4000 krokoch - pád kotvy skôr pokus zahodí a zvyšok krokov sa "
               "netrénuje; nepohnutá trieda sa počíta až na konci; zlyhanie -> trieda zablokovaná, nič ďalšie sa neskúša",
    "mix": "4/5 chyby otvorenej triedy, 1/5 ľahší sused ako položky, ktoré šampión na vstupnej skúške odpovedal správne "
           "(nové položky s ich znakmi, žiadny riadok sondy); platí pre každú triedu ako trvalá časť materiálu",
    "outcomes": "hĺbka 0 aj 1 držia a sudca prijme -> trieda zatvorená, po skúšobnej lehote hĺbka 2; hĺbka 0 drží a "
                "hĺbka 1 sa nepohne -> mix je primalý gradient, beh končí; hĺbka 0 padne aj s pätinou -> tieto dve triedy "
                "sa v jedných váhach spolu neudržia, koniec kurikula (nie väčšie jadro)",
}
# The Creator 26.11 18:47 - the third run, the projection (A-GEM): the segment is empty (the base challenger is gone)
# and the 11 lost depth-0 items are a tilt, not a subtype; both falls so far were a free gradient. Pure depth 1, and
# a step that would raise the loss of a memory of depth 0 (right answers, other seeds than the probe) loses that part.
POLICY_4 = json.loads(json.dumps(POLICY_2))
POLICY_4.update({
    "version": "224-4",
    "recipes": [{"id": "agem", "lr": "5e-5", "steps": 1000, "rows": 6000, "neighbour_share": 0.0,
                 "probe_at": [200, 500], "agem_memory_rows": 1000, "agem_batch": 8}],
    "keep_on_fall": True,
    "outcome_text": {
        "neighbour_fell": "{nb} padla aj s projekciou - nasadí sa obchádzka (226)",
        "other_fell": "nasadí sa obchádzka (226)",
        "no_move": "projekcia zasahuje ({agem}) a {cls} sa nepohla - nasadí sa obchádzka (226)",
    },
})
POLICY_4["definitions"] = {**POLICY_2["definitions"],
    "recipes": "jediný recept agem: čistá hĺbka 1 oba smery, lr 5e-5, 1000 krokov, balíčky na všetkých blokoch ako "
               "doteraz; pamäť: 1000 riadkov hĺbky 0 so správnou odpoveďou (nové semienka, nie sonda, znaky ako úlohy, "
               "ktoré šampión na vstupe odpovedal správne), 8 na krok; krok, ktorý by pamäti zvýšil stratu, sa o tú "
               "zložku oreže (A-GEM); sonda po 200, 500 a 1000 krokoch; checkpoint behu sa nemaže pri žiadnom výsledku",
    "mix": "bez suseda v materiáli: sused je len v pamäti projekcie",
    "outcomes": "hĺbka 1 stúpne a hĺbka 0 neklesne o viac ako 3 body -> sudca, 226 sa zahodí a toto je pravidlo; "
                "projekcia zasahuje a hĺbka 1 sa nepohne, alebo kotva padne -> nasadí sa 226 bez ďalšej otázky",
}
# The Creator 26.11 18:47 - the detour, only if the projection did not do it (224-4 blocked): v61's trunk frozen, a
# small package on the last block only (rank 4, zero at the start: the output is v61's), pure depth 1, no mark of the
# class (the same text the core reads). Then once, if the anchors held and depth 1 did not move: rank 16, and the end.
def _detour(version: str, rank: int, rank_note: str) -> dict:
    p = json.loads(json.dumps(POLICY_2))
    p.update({
        "version": version,
        "recipes": [{"id": f"obchadzka-r{rank}", "lr": "5e-5", "steps": 1000, "rows": 6000, "neighbour_share": 0.0,
                     "probe_at": [200, 500], "rank": rank, "last_blocks": 1}],
        "keep_on_fall": True,
        "outcome_text": {
            "neighbour_fell": "{nb} padla aj pri zmrazenom kmeni - jedna zmena stavu sa nedá dopočítať vedľa nuly; "
                              "protirečenie na v61 končí",
            "other_fell": "protirečenie na v61 končí",
            "no_move": rank_note,
        },
    })
    p["definitions"] = {**POLICY_2["definitions"],
        "recipes": f"jediný recept obchadzka-r{rank}: kmeň v61 zmrazený, prídavok len na poslednom bloku, hodnosť {rank}, "
                   "na začiatku nula (výstup = v61); čistá hĺbka 1 oba smery, bez značky triedy; lr 5e-5, 1000 krokov; "
                   "sonda po 200, 500 a 1000 krokoch, prvý pád kotvy zastaví zvyšok; checkpoint sa nemaže",
        "mix": "bez suseda: čistá hĺbka 1",
        "outcomes": "hĺbka 1 sa významne pohne a kotvy držia -> sudca ako obyčajný vyzývateľ; hĺbka 0 padne -> jedna "
                    "zmena stavu sa nedá dopočítať vedľa nuly, protirečenie na v61 končí; kotvy držia a hĺbka 1 sa "
                    "nepohne -> " + rank_note,
    }
    return p


POLICY_3 = _detour("224-3", 4, "kotvy držia a {cls} sa nepohla - hodnosť 4 je primalá; raz sa smie zdvihnúť na 16")
POLICY_5 = _detour("224-5", 16, "kotvy držia a {cls} sa nepohla ani s hodnosťou 16 - koniec")
# Patch 235 (the Creator 29.11 18:52): the run of classes sends an attempt to the judge by the lamps, with the very
# gate of the judge (judge.LAMP_GATE) - the decision before the judge and the judge's are the same number. The old
# probe is only reported. Sealed here, NOT started by itself (run_start_235 is called only on the Creator's word).
POLICY_6 = _detour("235-1", 16, "lampy: hĺbka 1 sa nepohla v oboch formách - koniec")
POLICY_6.update({
    "decide_by": "lamps",
    "lamp_gate": {"forms": ["forma0", "forma1"], "anchors": ["d0/forma0", "d0/forma1", "deduction"], "max_drop": 0.03,
                  "p": 0.05},
    "lamp_sets": [list(x) for x in (("d0", 0, 200), ("d0", 1, 200), ("d1", 0, 155), ("d1", 1, 155))],
    "material_avoids_lamp_sets": True,
    "recipes": [{"id": "lampy-r16", "lr": "5e-5", "steps": 1000, "rows": 6000, "neighbour_share": 0.0,
                 "probe_at": [200, 500], "rank": 16, "last_blocks": 1}],
    "prediction": {"d1/forma0": "+8 až +14 úloh zo 155 (z 108), párovo p < 0,05",
                   "d1/forma1": "+2 až +8 úloh zo 155 (zo 103); párový nárast je neistý",
                   "d0/forma1": "pokles 1 až 5 bodov (zo 168/200); nad 3 body = pád kotvy",
                   "d0/forma0": "pokles najviac 3 body (zo 175/200)", "deduction": "pokles najviac 2 body (zo 187/200)",
                   "basis": "r16 (224-5, ten istý recept, iné semienka) na nových úlohách: d1 +12 / +3, d0 -2 / -4, "
                            "deduction -1",
                   "pass_estimate": "skôr nie: rovnaký recept ako r16, ktorý v neznámej forme neprešiel"},
})
POLICY_7 = None                 # patch 236, below
POLICY_6["definitions"] = {**POLICY_5["definitions"],
    "recipes": "jediný recept lampy-r16: nový nulový prídavok na zmrazenom v61 (nie pokračovanie r16), len posledný "
               "blok, hodnosť 16; čistá hĺbka 1 oba smery, bez suseda a bez značky triedy; lr 5e-5, 1000 krokov; nové "
               "semienka; bránové sady lámp (známe aj neznáme) v materiáli nie sú",
    "probe": "sonda po 200, 500 a 1000 krokoch = čítanie z lámp na 4 nových sadách + deduction; prvý pád kotvy zastaví "
             "zvyšok; stará sonda sa len hlási",
    "to_judge": "k sudcovi ide len pokus, ktorý prejde bránou lámp (ako judge.LAMP_GATE): párový nárast d1 v známej aj "
                "neznámej forme, kotvy d0 v oboch formách a deduction najviac -3 body; chýbajúce meranie pokus zahodí",
}
DED_START, RECALL_START = 11000, 12000      # their own seeds (EXAM_SEED + ..; the judge's samples are 5000-7499)
LOG = Path("evo/director/classes.jsonl")
REG_CORE = Path("evo/director/register_core.jsonl")
REG_MECH = Path("evo/director/register_mechanism.jsonl")


def fingerprint(policy: dict) -> str:
    return hashlib.sha256(json.dumps(policy, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _write(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), **rec}, ensure_ascii=False) + "\n")


def log(rec: dict) -> None:
    _write(LOG, rec)


def register_mechanism(rec: dict) -> None:
    _write(REG_MECH, rec)


# ---- what an item is ---------------------------------------------------------------------------------------------

def feats(it: dict) -> dict:
    """depth, state changes along the chain (on <-> off), the start of the chain and the contradicted observation."""
    from evo.learning import thinking

    out = {"depth": (it.get("feat") or {}).get("depth"), "lang": it.get("lang"),
           "observations": (it.get("feat") or {}).get("observations")}
    got = thinking.conflict_path(it)
    if got:
        a, b, path = got
        facts = it["struct"]["facts"]
        out.update({"flips": sum(1 for r in path if bool(r[0][1]) != bool(r[1][1])),
                    "start": "on" if facts[a][1] else "off", "against": "on" if facts[b][1] else "off"})
    return out


def member(cls: str, f: dict) -> bool:
    d = f.get("depth")
    if "start" not in f or d is None:
        return False
    if cls == "d1":
        return d == 1 and f.get("flips") == 1          # one step that changes the state, either way
    if cls in ("d0", "d2", "d3"):
        return d == int(cls[1])
    if cls == "start-off":
        return d >= 1 and f["start"] == "off"
    if cls == "start-on":
        return d >= 1 and f["start"] == "on"
    return False


# ---- the probe: items of their own -------------------------------------------------------------------------------

_POOLS: dict[str, list] = {}


def pool(cls: str, n: int | None = None) -> list[dict]:
    """Probe items of a set from the gate's seeds (never in any material, never the judge's)."""
    n = n or POLICY["probe_n"]
    key = f"{cls}:{n}"
    if key not in _POOLS:
        from evo.engine import abilities as A
        from evo.learning import skills

        if cls == "deduction":
            out = [skills.item("deduction", skills.EXAM_SEED + DED_START + i, i % 2) for i in range(n)]
        elif cls == "recall-form":
            out = [skills.item("recall", skills.EXAM_SEED + RECALL_START + i, 1) for i in range(n)]
        else:
            out = []
            for i in range(4 * A.GATE_N):
                it = A.sentence_options(skills.item("conflict", skills.EXAM_SEED + A.GATE_START + i, 0))
                if it is not None and member(cls, feats(it)):
                    out.append(it)
                    if len(out) >= n:
                        break
        _POOLS[key] = out
    return _POOLS[key]


def probe_sets(cls: str, policy: dict) -> list[str]:
    """The class, its lighter neighbour and the anchors (each set once; an open class is not its own anchor)."""
    out = [cls]
    nb = policy["neighbour"].get(cls)
    for s in ([nb] if nb else []) + list(policy["anchors"]):
        if s and s != cls and s not in out:
            out.append(s)
    return out


def measure_probe(checkpoint: str, tokenizer: str, cls: str, policy: dict | None = None) -> dict:
    """Every probe set: conflict and deduction after thinking (the judge's cap, with the cut), recall/form answered at
    once (as the judge's recall/form). {set: {correct, n, accuracy, cut}}."""
    import torch

    from evo.engine import abilities as A
    from evo.learning import skills
    from nova.generate import load_checkpoint_model
    from nova.tokenizer import NovaTokenizer

    policy = policy or POLICY
    out = {}
    names = probe_sets(cls, policy)
    for name in [s for s in names if s != "recall-form"]:
        items = pool(name)
        conflict = name != "deduction"
        e = A.measure_think(checkpoint, tokenizer, len(items), items=items, keep_thoughts=conflict) or {}
        c = e.get("correct") or ""
        cuts = [f.get("cut", 0) for f in e.get("feat") or []]
        out[name] = {"correct": c, "n": len(c), "accuracy": round(c.count("1") / max(1, len(c)), 4),
                     "cut": round(sum(cuts) / max(1, len(cuts)), 4)}
        if conflict and e.get("thoughts"):              # patch 228: reported beside the probe, deciding nothing
            out[name].update(conclusion_columns(items, e["thoughts"]))
            out[name].update(lamp_columns(items, e["thoughts"], c))       # patch 233: reported too
    if "recall-form" in names:
        tok = NovaTokenizer.load(tokenizer)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load_checkpoint_model(checkpoint)
        model = model.float().to(device).eval()
        items = pool("recall-form")
        with torch.no_grad():
            picks = skills.score_options(model, tok, items, device, batch=8)
        del model
        c = "".join(str(int(p == it["answer"])) for p, it in zip(picks, items))
        out["recall-form"] = {"correct": c, "n": len(c), "accuracy": round(c.count("1") / max(1, len(c)), 4), "cut": None}
    return out


# Patch 228 (the Creator 27.11 14:42): two columns beside every conflict probe - reported, they decide nothing, never
# go to the judge and do not replace the probe. The conclusion is only what the thinking itself names (the numbers of
# its first and last observation line in the closing sentence, or its own "rozpor: x a y"); the pair built from the
# facts it states is a second column, marked as derived. A pair is right when the solver says the two observations
# cannot both hold (the generator leaves exactly one such pair).
_OBS_RX = re.compile(r"\((\d)\)\s*([^()]*?\.)")
_FACT_RX = re.compile(r"(?:lampa|lamp)\s+([A-Z])\s+(nesvieti|svieti|is off|is on)", re.I)
_SEG_RX = re.compile(r"\((\d)\)\s*([^;]*)")


def explicit_pair(thought: str):
    m = re.search(r"(?:rozpor|contradiction):\s*(\d)\s*(?:a|and)\s*(\d)", thought)
    if m:
        return tuple(sorted((int(m.group(1)), int(m.group(2)))))
    ns = [int(n) for n in re.findall(r"\((\d)\)", thought)]
    if len(ns) >= 2 and ns[0] != ns[-1] and re.search(r"protirečí|contradict", thought):
        return tuple(sorted((ns[0], ns[-1])))
    return None


def _fact(text: str):
    m = _FACT_RX.search(text)
    return (m.group(1).upper(), m.group(2).lower() in ("svieti", "is on")) if m else None


def derived_pair(it: dict, thought: str):
    """the observations that state the first and the last fact of the thinking (a right fact under a wrong number
    counts as its observation) - DERIVED by the meter, not said by the thinking"""
    obs = {int(n): _fact(t) for n, t in _OBS_RX.findall(it["prompt"])}
    segs = _SEG_RX.findall(thought)
    if len(segs) < 2:
        return None
    got = []
    for _, rest in (segs[0], segs[-1]):
        f = _fact(rest)
        m = [n for n, o in obs.items() if o == f and f is not None]
        if not m:
            return None
        got.append(m[0])
    return tuple(sorted(got)) if got[0] != got[1] else None


def pair_right(it: dict, pair) -> bool:
    from evo.learning import logic2

    if not pair:
        return False
    facts = [tuple(f) for f in it["struct"]["facts"]]
    rules = [(tuple(a), tuple(b)) for a, b in it["struct"]["rules"]]
    return (pair[0] - 1, pair[1] - 1) in set(logic2.conflict_pairs(rules, facts))


def conclusion_columns(items: list[dict], thoughts: list[str]) -> dict:
    v = "".join(str(int(pair_right(it, explicit_pair(t)))) for it, t in zip(items, thoughts))
    d = "".join(str(int(pair_right(it, derived_pair(it, t)))) for it, t in zip(items, thoughts))
    n = max(1, len(items))
    return {"zaver_vyslovny": round(v.count("1") / n, 4), "correct_vyslovny": v,
            "zaver_odvodeny": round(d.count("1") / n, 4), "correct_odvodeny": d}


# Patch 233 (the Creator 29.11 17:58): the reading from the lamps - reported beside every probe and every judged
# attempt, deciding nothing (judge.py has no condition on it). The facts the thinking names (a lamp and its state) are
# matched to the observations of the task (the derived pair of 228) and the option with exactly that pair is the
# answer; when the thinking names no such pair the probe's own answer stays (the hybrid). Three numbers: how often the
# lamps answered and how many of those were right, how often they were silent, and the hybrid.
LAMP_SEED0 = 900_000            # EXAM_SEED + this: fresh items of their own, never the gate, the judge or a material
LAMP_SETS = (("d0", 0, 200), ("d0", 1, 200), ("d1", 0, 155), ("d1", 1, 155))   # form 1 is never practised
_LAMP_POOLS: dict = {}


def _opt_pair(it: dict, k: int) -> tuple:
    obs = {int(n): t.strip().rstrip(".").lower() for n, t in _OBS_RX.findall(it["prompt"])}
    low = it["options"][k].lower()
    hit = sorted((low.find(t), n) for n, t in obs.items() if t and low.find(t) >= 0)
    return tuple(sorted(n for _, n in hit[:2]))


def lamp_read(it: dict, thought: str, ok: bool) -> tuple[bool, bool]:
    """(the hybrid's answer is right, the lamps answered)."""
    d = derived_pair(it, thought)
    d = tuple(sorted(d)) if d else None
    ks = [k for k in range(len(it["options"])) if d and _opt_pair(it, k) == d]
    return (ks[0] == it["answer"], True) if len(ks) == 1 else (bool(ok), False)


def lamp_columns(items: list[dict], thoughts: list[str], correct: str) -> dict:
    got = [lamp_read(it, t, c == "1") for it, t, c in zip(items, thoughts, correct)]
    answered = [r for r, a in got if a]
    hybrid = "".join(str(int(r)) for r, _ in got)
    return {"lampa_odpovedala": len(answered), "lampa_sedi": sum(answered), "lampa_mlcala": len(got) - len(answered),
            "hybrid": hybrid.count("1"), "correct_hybrid": hybrid}


def lamp_pool(cls: str, fmt: int, n: int) -> list[dict]:
    """The fresh items of the reading from the lamps (the same as the confirmation of 29.11, job 1993)."""
    key = (cls, fmt, n)
    if key not in _LAMP_POOLS:
        import os

        from evo.engine import abilities as A
        from evo.engine import commit_run as C
        from evo.learning import skills

        avoid = C.avoid_prompts()
        for d in ("data/drive_v1/commit/s1", "data/drive_v1/commit/s1k"):
            f = f"{d}/material.jsonl"
            if os.path.exists(f):
                avoid |= {json.loads(line)["prompt"] for line in open(f, encoding="utf-8")}
        out, i, s0 = [], 0, skills.EXAM_SEED + LAMP_SEED0 + (100_000 if fmt else 0)
        while len(out) < n and i < 200 * n:
            it = skills.item("conflict", s0 + i, fmt)
            i += 1
            if it["prompt"] in avoid or (it.get("base_prompt") or "") in avoid:
                continue
            it = A.sentence_options(it)
            if it is not None and member(cls, feats(it)):
                out.append(it)
        _LAMP_POOLS[key] = out
    return _LAMP_POOLS[key]


def lamp_prompts() -> set:
    """Every prompt of the lamp sets, the unknown form's also without its wrapping (what the material must avoid)."""
    out = set()
    for cls, fmt, n in LAMP_SETS:
        for it in lamp_pool(cls, fmt, n):
            out |= {it["prompt"], it.get("base_prompt") or it["prompt"]}
    return out


def lamp_decide(champion: dict | None, challenger: dict | None, cls: str, policy: dict) -> dict:
    """Patch 235: the decision before the judge by the lamps - the judge's own gate (judge.lamp_gate), so both say the
    same number. {"judge", "moved", "fell", "tests"} as decide() gives them; a missing measurement throws it away."""
    from evo.engine import judge

    if not champion or not challenger:
        return {"judge": False, "moved": False, "fell": ["lampy: meranie chýba"], "tests": {}}
    reasons, rep = judge.lamp_gate({"class": cls, "champion": champion, "challenger": challenger})
    fell = [r for r in reasons if "kotva" in r or "chýba" in r]
    moved = not [r for r in reasons if "nárastu" in r]
    return {"judge": not reasons, "moved": moved, "fell": fell, "tests": rep, "reasons": reasons}


def measure_lamps(checkpoint: str, tokenizer: str) -> dict:
    """The four fresh sets (depth 0 and 1, the known and the unknown form): probe, lamps and hybrid. Reported only."""
    from evo.engine import abilities as A

    out = {}
    for cls, fmt, n in LAMP_SETS:
        items = lamp_pool(cls, fmt, n)
        e = A.measure_think(checkpoint, tokenizer, len(items), items=items, keep_thoughts=True) or {}
        c = e.get("correct") or ""
        out[f"{cls}/forma{fmt}"] = {"n": len(c), "sonda": c.count("1"), "correct": c,
                                    **lamp_columns(items, e.get("thoughts") or [], c)}
    ded = pool("deduction")                             # patch 234: the anchor of the judge's gate (no lamps in it)
    e = A.measure_think(checkpoint, tokenizer, len(ded), items=ded) or {}
    c = e.get("correct") or ""
    out["deduction"] = {"n": len(c), "sonda": c.count("1"), "correct": c}
    return out


def one_sided(before: str, after: str) -> dict | None:
    from evo.learning.skills import mcnemar

    if not before or not after or len(before) != len(after):
        return None
    t = mcnemar(before, after)
    half = t["p"] / 2
    return {**t, "p_better": round(half if t["only_b"] > t["only_a"] else 1.0, 5),
            "p_worse": round(half if t["only_a"] > t["only_b"] else 1.0, 5),
            "before": round(before.count("1") / len(before), 4), "after": round(after.count("1") / len(after), 4)}


def decide(base: dict, now: dict, cls: str, policy: dict) -> dict:
    """moved: the class significantly better; fell: the neighbour or an anchor below the hold (its lower bound) or
    down more than the noise against the entrance exam (policy["definitions"]["anchor_fell"])."""
    from evo.engine.abilities import wilson_low

    p = policy["p"]
    tests = {k: one_sided((base.get(k) or {}).get("correct"), (now.get(k) or {}).get("correct")) for k in now}
    t = tests.get(cls)
    moved = bool(t and t["p_better"] < p)

    def low_of(e):
        return wilson_low((e or {}).get("correct", "").count("1"), (e or {}).get("n") or 0)

    def down(k, x):
        if x["before"] - x["after"] > policy["anchor_noise"]:
            return True
        # 224-2: the hold applies to an anchor that held at the entrance; one under it (recall/form 0.33) falls only
        # by a drop larger than the noise - in 224-1 it "fell" at 0.33 -> 0.34
        held = low_of(base.get(k)) >= policy["hold"] or not policy.get("hold_only_if_held")
        return held and low_of(now.get(k)) < policy["hold"]
    fell = [k for k, x in tests.items() if k != cls and x and down(k, x)]
    return {"class": cls, "moved": moved, "fell": fell, "judge": moved and not fell,
            "tests": {k: {x: v[x] for x in ("before", "after", "only_a", "only_b", "p_better", "p_worse")}
                      for k, v in tests.items() if v},
            "cut": {k: (now.get(k) or {}).get("cut") for k in now},
            "columns": {k: {c: [(base.get(k) or {}).get(c), (now.get(k) or {}).get(c)] for c in ("zaver_vyslovny", "zaver_odvodeny")}
                        for k in now if "zaver_vyslovny" in (now.get(k) or {})}}


def holds(entry: dict | None, policy: dict) -> bool:
    from evo.engine.abilities import wilson_low

    if not entry or not entry.get("n"):
        return False
    return wilson_low(entry["correct"].count("1"), entry["n"]) >= policy["hold"]


# ---- the run -----------------------------------------------------------------------------------------------------

def run_of(state: dict) -> dict | None:
    return (state.get("curriculum") or {}).get("run")


def start_run(state: dict, policy: dict | None = None, why: str = "") -> dict:
    """The policy is sealed into the run: a copy and its fingerprint; nothing reads POLICY again during the run."""
    policy = json.loads(json.dumps(policy or POLICY))
    run = {"policy": policy, "fingerprint": fingerprint(policy), "started": time.strftime("%Y-%m-%d %H:%M"),
           "champion_at_start": state["champion"]["name"], "status": "entrance", "active": None, "recipe": 0,
           "thrown_in_a_row": 0, "no_move": 0, "attempts": 0, "closed": {}, "blocked": None, "base": {},
           "crash_repeats": 0, "why": why}
    state.setdefault("curriculum", {})["run"] = run
    log({"event": "run_start", "fingerprint": run["fingerprint"], "policy": policy, "why": why})
    return run


def base_probe(state: dict, world, cls: str) -> dict | None:
    """The champion's probe for a class (once per champion and class: the entrance exam of that class)."""
    run = run_of(state)
    champ = state["champion"]
    b = run["base"].setdefault(champ["name"], {})
    if cls not in b:
        got = world.probe(champ["checkpoint"], cls, run["policy"]) if hasattr(world, "probe") else None
        if not got:
            return None
        b[cls] = got
        run["base"] = {n: v for n, v in list(run["base"].items())[-3:]} | {champ["name"]: b}
        log({"event": "class_base", "champion": champ["name"], "class": cls,
             "accuracy": {s: v["accuracy"] for s, v in got.items()}, "cut": {s: v["cut"] for s, v in got.items()},
             "zaver": {s: {c: v.get(c) for c in ("zaver_vyslovny", "zaver_odvodeny")} for s, v in got.items() if "zaver_vyslovny" in v}})
    return b[cls]


def entrance(state: dict, world) -> str | None:
    """Which class is open: the first in the order that does not hold, all before it holding. Measured on the
    champion; the errors of the open class go to the core's register. None: every class holds (the ceiling)."""
    run = run_of(state)
    pol = run["policy"]
    for cls in pol["order"]:
        if cls in run["closed"]:
            continue
        b = base_probe(state, world, cls)
        if b is None:
            return "?"                                  # could not measure now; the caller waits
        entry = b.get(cls)
        if holds(entry, pol):
            continue
        errs = [i for i, ok in enumerate((entry or {}).get("correct") or "") if ok == "0"]
        _write(REG_CORE, {"champion": state["champion"]["name"], "class": cls, "errors": len(errs),
                          "n": (entry or {}).get("n"), "accuracy": (entry or {}).get("accuracy"),
                          "items": errs[:400], "source": "vstupná skúška (sonda šampióna)"})
        return cls
    return None


def material_rows(cls: str, base: dict, n: int, seed: int, neighbour: str | None = None,
                  share: float = 0.0, avoid_lamps: bool = False, forms: list | None = None) -> tuple[list[str], dict]:
    """n rows: (1 - share) of the class, like the core's errors in it, with the traps (see the module); share of the
    lighter neighbour like the items the champion answered RIGHT at the entrance (224-2: no hole of an anchor is
    practised, no probe row is used)."""
    k = int(round(n * share)) if neighbour and share else 0
    rows, count = _rows_like(cls, base, n - k, seed, wrong=True, avoid_lamps=avoid_lamps, forms=forms)
    if k:
        more, c2 = _rows_like(neighbour, base, k, seed + 7919, wrong=False)
        rows += more
        count["neighbour"] = {"class": neighbour, "rows": len(more), "depth": c2["depth"]}
        random.Random(seed).shuffle(rows)
    return rows, count


def _rows_like(cls: str, base: dict, n: int, seed: int, wrong: bool = True, avoid_lamps: bool = False,
               forms: list | None = None) -> tuple[list[str], dict]:
    from evo.engine import abilities as A
    from evo.learning import skills, thinking

    items = pool(cls)
    corr = (base.get(cls) or {}).get("correct") or ""
    errs = [feats(it) for it, ok in zip(items, corr) if ok == ("0" if wrong else "1")] or [feats(it) for it in items]
    avoid = {e["prompt"] for e in skills.exam_items("conflict", 400)} \
        | {e["prompt"] for e in skills.exam_items("conflict", 200, start=1000)} | A.gate_prompts()
    if avoid_lamps:                                     # patch 235: the gate's lamp sets are never material
        avoid |= lamp_prompts()
    way = {0: thinking.conflict_way, 1: thinking.conflict_way, 2: thinking.conflict_way_compact,
           3: thinking.conflict_way_compact}
    want: dict = {}
    out, count = [], {"depth": {}, "flips": {}, "start": {}, "against": {}, "lang": {}}
    s = thinking.CURR_SEED + 3_000_000 + (seed % 1000) * 60_000
    tries = 0
    while len(out) < n and tries < 200 * n:
        tries += 1
        fmt = int(forms[len(out) % len(forms)]) if forms else 0      # patch 236: the forms of the question in turn
        it = skills.item("conflict", s, fmt)
        s += 1
        if it["prompt"] in avoid or (it.get("base_prompt") or it["prompt"]) in avoid:
            continue
        f = feats(it)
        if not member(cls, f):
            continue
        target = errs[len(out) % len(errs)]
        if (f["lang"], f["observations"]) != (target["lang"], target["observations"]) and tries % 40:
            continue
        sides = [("against", f["against"])] + ([("start", f["start"])] if cls != "start-off" else [])
        if any(want.get(sd, 0) > len(out) / 2 + 1 for sd in sides) and tries % 40:
            continue
        w = way[f["depth"]](it)
        if not w:
            continue
        for sd in sides:
            want[sd] = want.get(sd, 0) + 1
        out.append(thinking._depth_row(it, w, f"class-{cls}" if wrong else f"class-neighbour-{cls}"))
        for k in count:
            v = str(f.get(k))
            count[k][v] = count[k].get(v, 0) + 1
    random.Random(seed).shuffle(out)
    return out, count


def recipe_for(state: dict, cls: str, base: dict, seed: int, material) -> tuple[str, dict, dict]:
    run = run_of(state)
    r = run["policy"]["recipes"][run["recipe"]]
    lk = {"avoid_lamps": True} if run["policy"].get("material_avoids_lamp_sets") else {}   # patch 235 only
    if r.get("forms"):
        lk["forms"] = list(r["forms"])                  # patch 236 only
    rows, count = material_rows(cls, base, int(r["rows"]), seed, run["policy"]["neighbour"].get(cls),
                                float(r.get("neighbour_share", 0.0)), **lk)
    memory = None
    nb = run["policy"]["neighbour"].get(cls)
    if r.get("agem_memory_rows") and nb:                # patch 227: the memory of the projection
        mrows, mcount = _rows_like(nb, base, int(r["agem_memory_rows"]), seed + 104729, wrong=False)
        memory = Path("data/drive_v1/agem-memory")
        memory.mkdir(parents=True, exist_ok=True)
        (memory / "material.jsonl").write_text("\n".join(mrows) + "\n", encoding="utf-8")
        count["agem_memory"] = {"class": nb, "rows": len(mrows), "depth": mcount["depth"], "start": mcount["start"]}
    name = f"self:class-{cls}-{r['id']}-{run['attempts'] + 1}"
    recipe = {"steps": int(r["steps"]), "trainer": "package", "package": int(r.get("rank", 16)), "flags": {"--lr": r["lr"]},
              **({"last_blocks": int(r["last_blocks"])} if r.get("last_blocks") and not r.get("blocks") else {}),
              **({"blocks": [int(b) for b in r["blocks"]]} if r.get("blocks") else {}),
              **({"probe_at": list(r["probe_at"])} if r.get("probe_at") else {}),
              **({"agem_memory": str(memory), "agem_batch": int(r.get("agem_batch", 8))} if memory else {}),
              **({"keep_on_fall": True} if run["policy"].get("keep_on_fall") else {}),
              "material": material(rows, seed) if rows else None, "probe": {"class": cls},
              "self": {"author": "core-self", "target": "skills/conflict/think", "class": cls, "recipe": r["id"],
                       "policy": run["fingerprint"]}}
    return name, recipe, count


def block(run: dict, why: str) -> None:
    run.update({"status": "blocked", "blocked": {"class": run.get("active"), "why": why, "outcome": run.get("outcome"),
                                                 "date": time.strftime("%Y-%m-%d %H:%M")}})
    log({"event": "run_blocked", "class": run.get("active"), "why": why, "outcome": run.get("outcome")})


def next_recipe(run: dict) -> str:
    """The next recipe of the policy once the current one dropped an anchor or moved nothing (never both at once)."""
    if run["recipe"] + 1 < len(run["policy"]["recipes"]):
        run["recipe"] += 1
        return f" - ďalší recept podľa politiky: {run['policy']['recipes'][run['recipe']]['id']}"
    return ""


def after(state: dict, rec: dict) -> dict:
    """Count the attempt by the policy: close, retire a recipe, block - never a new recipe."""
    run = run_of(state)
    pol = run["policy"]
    cls = run["active"]
    r = pol["recipes"][run["recipe"]]
    pr = rec.get("probe") or {}
    what = "?"
    # a crash: the training failed, or nothing was measured at all (no probe, no verdict)
    crashed = rec.get("rc") not in (0, None) or (not rec.get("probe") and not rec.get("verdict"))
    if crashed:
        if run["crash_repeats"] < pol["crash_repeats"]:
            run["crash_repeats"] += 1
            what = "pád pokusu - jeden technický opakovací beh (neráta sa)"
        else:
            block(run, "pokus padol aj pri opakovaní - technická chyba, nie dôkaz o triede")
            what = "technický blok"
        log({"event": "class_attempt", "class": cls, "name": rec.get("recipe"), "what": what})
        return {"class": cls, "what": what}
    run["crash_repeats"] = 0
    run["attempts"] += 1
    reason = None
    if pr.get("error"):
        what = "sonda sa nedala zmerať - rozhodol sudca"
    if rec.get("released"):
        run["closed"][cls] = {"champion": rec["released"], "recipe": r["id"], "date": time.strftime("%Y-%m-%d %H:%M"),
                              "tests": pr.get("tests")}
        run.update({"status": "probation", "active": None, "recipe": 0, "thrown_in_a_row": 0, "no_move": 0,
                    "last_closed": cls})
        what = "uzavretá - skúšobná lehota, ďalšia trieda až po nej"
        reason = "prijatý"
    elif pr.get("fell"):
        run["thrown_in_a_row"] += 1
        what = reason = "kotva padla: " + ", ".join(pr["fell"])
        register_mechanism({"recipe": rec.get("recipe"), "class": cls, "policy": run["fingerprint"], "end": "kotva padla",
                            "anchors": pr["fell"], "tests": pr.get("tests"), "large_core": "nespúšťať"})
        what += next_recipe(run)
    elif not pr.get("moved") and not pr.get("error"):
        run["thrown_in_a_row"] = 0
        run["no_move"] += 1
        what = reason = "trieda sa nepohla"
        register_mechanism({"recipe": rec.get("recipe"), "class": cls, "policy": run["fingerprint"],
                            "end": "trieda sa nepohla", "tests": pr.get("tests")})
        what += next_recipe(run)
    else:                                               # moved, anchors held (or no probe): the judge refused
        run["thrown_in_a_row"] = 0
        why = "; ".join(((rec.get("verdict") or {}).get("reasons") or [])[:3])
        register_mechanism({"recipe": rec.get("recipe"), "class": cls, "policy": run["fingerprint"],
                            "end": "sudca odmietol", "why": why, "tests": pr.get("tests")})
        if run["recipe"] + 1 < len(pol["recipes"]):
            run["recipe"] += 1
            what = f"sudca odmietol ({why}) - recept {r['id']} vyradený, ďalší podľa politiky: {pol['recipes'][run['recipe']]['id']}"
        else:
            block(run, f"sudca odmietol aj posledný recept politiky ({why})")
            what = "sudca odmietol posledný recept - trieda zablokovaná"
        reason = "sudca odmietol"
    if run["status"] == "open":
        b = pol["budget"]
        if "outcomes" in pol["definitions"] and (run["thrown_in_a_row"] >= b["thrown_in_a_row"] or run["no_move"] >= b["no_move"]):
            nb = pol["neighbour"].get(cls)
            ot = pol.get("outcome_text")
            ag = rec.get("agem") or {}
            fmt = {"nb": nb, "cls": cls, "agem": f"orezaných {ag.get('projected', '?')} z {ag.get('steps', '?')} krokov"}
            if ot and pr.get("fell") and nb in pr["fell"]:
                what += " | výsledok: " + ot["neighbour_fell"].format(**fmt)
            elif ot and pr.get("fell"):
                what += " | výsledok: padla iná kotva (" + ", ".join(pr["fell"]) + ") - " + ot["other_fell"].format(**fmt)
            elif ot:
                what += " | výsledok: " + ot["no_move"].format(**fmt)
            elif pr.get("fell") and nb in pr["fell"]:
                what += f" | výsledok: {nb} padla aj so susedom v materiáli - triedy {nb} a {cls} sa v jedných váhach spolu neudržia, koniec kurikula"
            elif pr.get("fell"):
                what += " | výsledok: padla iná kotva (" + ", ".join(pr["fell"]) + ")"
            else:
                what += f" | výsledok: {nb or 'sused'} drží, {cls} sa nepohla - mix je primalý gradient, beh končí"
            run["outcome"] = what
        if run["thrown_in_a_row"] >= b["thrown_in_a_row"]:
            block(run, f"{run['thrown_in_a_row']} zahodené pokusy po sebe (kotva)")
        elif run["no_move"] >= b["no_move"]:
            block(run, f"{run['no_move']} pokusy bez posunu triedy")
    log({"event": "class_attempt", "class": cls, "name": rec.get("recipe"), "recipe": r["id"], "what": what,
         "reason": reason, "released": rec.get("released"), "status": run["status"],
         "probe": {x: pr.get(x) for x in ("moved", "fell", "tests", "cut", "columns")}})
    return {"class": cls, "what": what, "status": run["status"]}


def teacher_admits(run: dict, recipe: dict) -> tuple[bool, str]:
    """A teacher's hypothesis enters only if it names the open class and an anchor it may hurt."""
    cls, anchors = run.get("active"), set(run["policy"]["anchors"])
    named = recipe.get("class") or (recipe.get("self") or {}).get("class")
    risk = recipe.get("anchor") or recipe.get("risk")
    if named != cls:
        return False, f"mieri mimo otvorenej triedy {cls}"
    if risk not in anchors:
        return False, "nemenuje kotvu, ktorú môže zraniť"
    return True, ""


# Patch 236 (the Creator 30.11 18:57-18:58): ONE factor changed against 235-1 - the material asks the question in many
# forms (0 and 2-11, never 1: the unknown form of the lamp gate stays unknown). Everything else is 235-1: a new zero
# package on frozen v61, the last block (9, an N block), rank 16, pure depth 1 both ways, the gate of the lamps before
# the judge and in the judge. Sealed here, started only on the Creator's word.
POLICY_7 = json.loads(json.dumps(POLICY_6))
POLICY_7.update({
    "version": "236-1",
    "recipes": [{**POLICY_6["recipes"][0], "id": "formy-r16", "forms": [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]}],
    "outcome_text": {**POLICY_6["outcome_text"], "no_move": "lampy: ani s formami v materiáli sa hĺbka 1 nepohla v oboch formách - koniec"},
    "prediction": {"d1/forma0": "+6 až +12 zo 155 (z 108), párovo p < 0,05",
                   "d1/forma1": "+4 až +12 zo 155 (zo 103); párový nárast p < 0,05 je hypotéza tohto behu",
                   "d0/forma1": "pokles najviac 3 body (zo 168/200)", "d0/forma0": "pokles najviac 3 body (zo 175/200)",
                   "deduction": "pokles najviac 2 body (zo 187/200)",
                   "basis": "235-1 (jedna forma v materiáli): d1 +10 / +1; zmenený je len počet foriem v materiáli",
                   "if_not": "ak sa neznáma forma nepohne ani teraz, rozmanitosť formulácií na poslednom N bloku nestačí"},
})
POLICY_7["definitions"] = {**POLICY_6["definitions"],
    "recipes": "jediný recept formy-r16: ako lampy-r16 (235-1), len materiál kladie otázku vo formách 0 a 2-11 "
               "(nikdy 1) striedavo; nový nulový prídavok na zmrazenom v61, blok 9, hodnosť 16, lr 5e-5, 1000 krokov"}


# Patch 237 (the Creator 30.11 20:14): ONE factor changed against 235-1 - the package sits on one S block (slot memory)
# instead of block 9 (an N block). Three runs on block 9 (r16, 235-1, 236-1) moved only the known form. Which S block is
# NOT chosen after the run: the rule below is sealed now, before the slot measurement of v61 is read, and only picks
# the block from that measurement (reading of one S block switched off, lamp hybrid on the four sets).
S_RULE = {"min_drop": 8, "sets": ["d1/forma0", "d1/forma1"],
          "text": "S blok sa vyberie, len ak vypnuté čítanie len toho bloku zníži hybrid lámp d1 v známej AJ neznámej "
                  "forme aspoň o 8 zo 155; spomedzi takých ten s najväčším menším z dvoch poklesov, pri rovnosti "
                  "neskorší blok; ak žiadny, beh sa nerobí a hĺbka 1 ide do registra nevyriešených"}


def choose_s_block(sloty: dict) -> tuple[int | None, dict]:
    """The S block of the sealed rule from the slot measurement (sloty-v61.json), or None with the drops."""
    h = sloty.get("hybrid") or {}
    base = h.get("v61") or {}
    drops = {}
    for i in sloty.get("S") or []:
        off = h.get(f"bez_citania_{i}")
        if off and all(k in off and k in base for k in S_RULE["sets"]):
            drops[int(i)] = {k: base[k] - off[k] for k in S_RULE["sets"]}
    ok = [(min(v.values()), i) for i, v in drops.items() if all(x >= S_RULE["min_drop"] for x in v.values())]
    return (max(ok)[1] if ok else None), drops


def policy_237(block: int) -> dict:
    p = json.loads(json.dumps(POLICY_6))
    r = {k: v for k, v in POLICY_6["recipes"][0].items() if k != "last_blocks"}
    p.update({
        "version": "237-1",
        "recipes": [{**r, "id": f"slot-s{block}-r16", "blocks": [int(block)]}],
        "s_rule": S_RULE,
        "outcome_text": {**POLICY_6["outcome_text"],
                         "no_move": f"lampy: ani prídavok na S bloku {block} nepohol hĺbku 1 v oboch formách - koniec"},
        "prediction": {"d1/forma0": "+4 až +12 zo 155 (z 108), párovo p < 0,05",
                       "d1/forma1": "+4 až +12 zo 155 (zo 103); párový nárast p < 0,05 je hypotéza tohto behu",
                       "d0/forma1": "pokles najviac 3 body (zo 168/200)",
                       "d0/forma0": "pokles najviac 3 body (zo 175/200)",
                       "deduction": "pokles najviac 2 body (zo 187/200)",
                       "basis": "235-1 (blok 9): d1 +10 / +1; 236-1 (blok 9, formy): +9 / -11; zmenený je len blok",
                       "if_not": "ak sa neznáma forma nepohne ani na S bloku, prídavky na hĺbku 1 končia a hĺbka 1 "
                                 "ide do registra nevyriešených"},
    })
    p["definitions"] = {**POLICY_6["definitions"],
        "recipes": f"jediný recept slot-s{block}-r16: ako lampy-r16 (235-1), len prídavok je na bloku {block} (S, "
                   "pamäť slotov) namiesto bloku 9; rovnaké vrstvy (fc_a, fc_b, fc_out, mixer.out), hodnosť 16, "
                   "nový nulový prídavok na zmrazenom v61, lr 5e-5, 1000 krokov, materiál ako 235-1"}
    return p
