"""Patch 240 (the Creator 5.12 12:46, 12:51): the first block - the copy of the opening observation (its number and its polarity)
- one sealed run on the frozen trunk of the 170M core. Prepared and sealed here; it is NOT started by itself: only
`start` with the Creator's sentence written after the sealed policy runs it.

Why: the analysis of the 119 errors (5.12) - on the 170M the first wrong numbered line is a wrong number or a flipped
negation in 49 of 71 failures; S (those standing only after a sentence about a rule) is 20 of 49, 41 % - under the
Creator's threshold of a half, so the first block is the opening observation. That half of the flipped negations stand
after a rule is written to the register; the block does not change because of it.

    python -m evo.engine.blok_run policy          # the sealed policy and its fingerprint
    python -m evo.engine.blok_run prepare         # the trunk with the new block, the material and the five checks
    python -m evo.engine.blok_run start --sentence "<the Creator's sentence>"   # only on the Creator's word
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

from evo.engine import classes as K

DIR = Path("evo/director/blok240")
TRUNK = "evo/director/kept/NOVA8-170M-koniec-1415000.pt"
SETS = "evo/director/hlbka-sady-z014.json"
GATE_V61 = "/home/roppik/nova-agent/outbox/hlbka-z014-koniec-best-krok1415000.json"
FORMS = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]            # never 1: the gate's form
SEED0 = 9_500_000                                       # never z014 (7 000 000+), the battery (8 000 000+), the lamps
POLICY = {
    "version": "240-2",
    "problem": "hĺbka 1 v neznámej forme: prvý zlom je prepis úvodného pozorovania (číslo a polarita)",
    "trunk": {"core": "NOVA8-170M", "checkpoint": "koncový, krok 1 415 000 (vybraný anglickou validáciou)", "frozen": True},
    "block": {"what": "jeden nový blok navrchu (add_layer, typ N ako posledný blok), na začiatku výstup = kmeň "
                      "(obe zvyškové vetvy nulové); učí sa celý blok, nič iné; žiadne prídavky, hodnosť 4 ani 16 sa neskúša",
              "position": "top", "kind": "N"},
    "material": {"what": "len úvodné pozorovanie: za otázkou <think> a prvý očíslovaný riadok ako DOSLOVNÁ KÓPIA citovaného "
                         "úseku zadania (zhoda reťazca, nie parafráza ani veta z pamäte) - pozorovanie, z ktorého riešiteľova "
                         "cesta k rozporu vychádza; strata len na tom riadku",
                 "pairs": "dvojice z nových semienok a viacerých foriem, ktoré sa líšia LEN číslom (úvodné pozorovanie "
                          "vymenené s iným, riadok sa kopíruje s novým číslom) alebo LEN polaritou (svieti/nesvieti v "
                          "úvodnom pozorovaní otočené, riadok sa kopíruje otočený); nikdy chyby z koncovej brány",
                 "copy_head": "kmeň má kopírovaciu hlavu (copy_dim 128): cieľ je práve citovaný úsek, aby ho blok mohol kopírovať",
                 "not_in_material": ["ohyb záveru za pravidlom", "21 úloh, kde odpis sedí a reťaz sa točí (krok)",
                                     "akékoľvek pravidlo alebo záver - to je ďalší blok"],
                 "forms": FORMS, "lang": "en", "rows": 6000, "seed0": SEED0,
                 "never": ["forma 1 (forma brány)", "úlohy zo sád z014 (d8fb3a88dbf4e1a9) aj bez obalu", "lampové sady",
                           "materiál a sondy záväzku"],
                 "text_beside": "polovica dávky je anglický text kmeňa (data/bulk_170_v1), ako pri každom balíčkovom tréningu"},
    "recipe": {"steps": 1000, "lr": "5e-5", "batch": 16, "probe_at": [200, 500, 1000]},
    "probe": {"sets": "sady z014 (d8fb3a88dbf4e1a9), 300 anglických úloh každá",
              "uvodny_riadok": "prvý očíslovaný riadok myslenia = pozorovanie zadania pod tým istým číslom (lampa aj "
                               "polarita); na neznámej forme d0 a d1 (600 úloh), párovo voči kmeňu; chyby úvodného "
                               "riadku rozdelené: zlé číslo / otočená polarita / iné (lampa mimo zadania, žiadny riadok); "
                               "zhoda reťazca s citovaným úsekom len hlásená",
              "step0": "pred prvým krokom sonda na kmeni s novým blokom na nule: musí zopakovať bránu (170M d1/forma1 "
                       "229 z 300, tie isté úlohy) a hĺbku 0 (300 a 297) presne, úloha po úlohe; ak nie, beh stojí - kmeň "
                       "nebol zmrazený",
              "device": "všetky sondy na procesore ako z014 (tie isté podmienky, tréning medzi sondami stojí)",
              "brana": "d1/forma1, lampy v myslení, párovo voči v61 (232 z 300, tie isté úlohy)",
              "kotvy": "d1/forma0, d0/forma0, d0/forma1 - lampy, voči kmeňu, pokles najviac 3 body (9 z 300)",
              "nothing_released": "kým sonda beží, nič sa nevydáva"},
    "prediction": {"uvodny_riadok_neznama": "párovo stúpne voči kmeňu (viac získaných ako stratených, jednostranne p < 0,05)",
                   "brana_d1_neznama": "párovo nad v61 (232), viac získaných ako stratených, jednostranne p < 0,05",
                   "d1_znama": "smie stáť, nesmie klesnúť o viac ako 3 body", "d0_obe": "nesmie klesnúť o viac ako 3 body"},
    "outcomes": {"brana_presla": "úvodný riadok stúpne, brána nad v61, kotvy držia - prvý kladný výsledok; šampión ostáva "
                                 "v61, vydanie chce osobitnú vetu Tvorcu",
                 "blok_spravil_pracu": "úvodný riadok stúpne, brána nie (kotvy držia) - blok svoju prácu spravil, medzeru "
                                       "d1 nezatvoril; ďalší beh sa sám nespustí",
                 "zlyhal": "úvodný riadok na neznámej forme nestúpne, alebo klesne kotva, alebo stúpne len forma, ktorú blok "
                           "videl - beh zlyhal a druhý recept nie je"},
    "first_anchor_fall_stops": True,
    "champion": "v61 ostáva v každom prípade",
    "register_note": "polovica otočených negácií na 170M (15 z 29) stojí až za vetou o pravidle - zapísané, blok sa nemení",
}
FP_2 = K.fingerprint(POLICY)                            # 240-2, sealed 5.12 (0f4f3f1c8e9c85ea) - kept as it was
# 240-3 (the Creator 5.12 13:46): the step, the learning rate and when the probe stops the run written into the seal
# itself, before any code of the start; the known form of depth 1 joins step 0; step 0 records the opening line's base.
POLICY_3 = json.loads(json.dumps(POLICY))
POLICY_3.update({
    "version": "240-3",
    "sealed_after": "240-2 (0f4f3f1c8e9c85ea) - nezmenená; 240-3 len dopisuje vety Tvorcu z 5.12 13:46",
    "recipe": {"lr": "5e-5", "steps_max": 1000, "batch": 16, "probe_at": [0, 200, 500, 1000],
               "text_beside": "data/bulk_170_v1"},
    "step0": {"must_repeat_item_by_item": {"d1/forma1": 229, "d0/forma0": 300, "d0/forma1": 297, "d1/forma0": 259},
              "of": "170M z koncovej brány z014 (krok 1 415 000), tie isté úlohy",
              "records": "základ zhody úvodného riadku na neznámej forme, zvlášť zlé číslo a zvlášť otočená polarita",
              "else": "beh stojí, tréning sa nezačne - kmeň nebol zmrazený"},
    "anchor": "pokles hĺbky 0 (d0/forma0, d0/forma1) alebo známej formy d1 o viac ako 3 body (9 z 300) voči kroku 0; "
              "prvý taký pokles zastaví zvyšok behu",
    "no_second_recipe": "ak po 1000 krokoch úvodný riadok na neznámej forme párovo nestúpil, druhý recept nie je",
    "loss": "strata len z prvého riadku; ak by do nej vošla celá odpoveď (alebo čokoľvek okrem riadku), beh sa nespustí",
})
FP_3 = K.fingerprint(POLICY_3)
# 240-4 (the Creator 5.12 20:06, 20:16): the decision of point 2 is the opening line on the unknown form of depth 1 ONLY
# (300 tasks) - depth 0 is almost full in the copy and mixed with depth 1 the paired test would pass without depth 1
# moving; the unknown d0 is only reported. And the confirmation set (b781179a7a374d0f), after a block passed on z014.
POLICY_4 = json.loads(json.dumps(POLICY_3))
POLICY_4.update({
    "version": "240-4",
    "sealed_after": "240-3 (feed1073b60ad8cb) - nezmenená; 240-4 mení len rozhodnutie bodu 2 a pridáva potvrdzovaciu sadu",
    "decision": "úvodný riadok na neznámej forme d1 (300 úloh z014 d1/forma1), párovo voči kroku 0, viac získaných ako "
                "stratených a jednostranne p < 0,05; neznáma d0 sa len hlási",
    "confirmation": {"set": "evo/director/potvrdzovacia-sada-d1.json", "fingerprint": "b781179a7a374d0f",
                     "when": "len keď blok prešiel na z014 (úvodný riadok d1 stúpol, kotvy držia) - nikdy pred behom ani pri "
                             "sonde po 200 a 500",
                     "compare": "s krokom 0 toho istého kmeňa (nie s 232): úvodný riadok párovo stúpne, jednostranne p < 0,05; "
                                "ak výrok bol brana_presla, aj lampy párovo stúpnu",
                     "else": "ak z014 prejde a táto sada nie, blok neprešiel; druhá sada sa nelosuje"},
})
FP_4 = K.fingerprint(POLICY_4)
FP = FP_2                                              # the name 240-2 sealed under; the run uses FP_3
OBS = re.compile(r"\((\d)\)\s*lamp\s+([A-Z])\s+is\s+(on|off)", re.I)


def opening_ok(it: dict, thought: str) -> bool:
    """The first numbered line of the thinking is the task's observation under the same number (lamp and polarity)."""
    m = OBS.search(thought or "")
    if not m:
        return False
    k, L, s = int(m.group(1)), m.group(2).upper(), m.group(3).lower() == "on"
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    return 1 <= k <= len(facts) and facts[k - 1] == (L, s)


SPAN = re.compile(r"\((\d)\)\s*Lamp\s+([A-Z])\s+is\s+(on|off)(?=\.)")


def spans(prompt: str) -> dict[int, re.Match]:
    return {int(m.group(1)): m for m in SPAN.finditer(prompt)}


def opening_line(it: dict) -> str | None:
    """The opening line the material teaches: the VERBATIM span of the task (string match, never a paraphrase) of the
    observation the solver's way to the contradiction starts from."""
    from evo.learning import thinking as T
    it = {**it, "struct": {"facts": [tuple(f) for f in it["struct"]["facts"]],
                           "rules": [(tuple(a), tuple(b)) for a, b in it["struct"]["rules"]]}}
    cp = T.conflict_path(it)
    if not cp:
        return None
    m = spans(it["prompt"]).get(cp[0] + 1)
    return m.group(0) if m else None


def twins(prompt: str, line: str) -> list[tuple[str, str, str]]:
    """Two twins of a task that differ from it ONLY in the number of the opening observation (swapped with the next one)
    or ONLY in its polarity; each with the opening line copied verbatim from the twin. [(kind, prompt, line)]"""
    sp = spans(prompt)
    k = int(re.match(r"\((\d)\)", line).group(1))
    out = []
    j = k + 1 if (k + 1) in sp else k - 1
    if j in sp:
        a, b = sp[k], sp[j]
        ta, tb = a.group(0)[a.group(0).index(")") + 1:], b.group(0)[b.group(0).index(")") + 1:]
        x, y = sorted([(a.start(), a.end(), f"({k}){tb}"), (b.start(), b.end(), f"({j}){ta}")])
        p2 = prompt[:x[0]] + x[2] + prompt[x[1]:y[0]] + y[2] + prompt[y[1]:]
        out.append(("cislo", p2, f"({j}){ta}"))
    a = sp[k]
    flip = a.group(0)[:-2] + "off" if a.group(0).endswith("on") else a.group(0)[:-3] + "on"
    out.append(("polarita", prompt[:a.start()] + flip + prompt[a.end():], flip))
    return out


def avoid_prompts() -> set:
    from evo.engine import commit_run as C
    d = json.loads(Path(SETS).read_text(encoding="utf-8"))
    out = K.lamp_prompts() | C.avoid_prompts()
    for v in d["sets"].values():
        for it in v:
            out |= {it["prompt"], it.get("base_prompt") or it["prompt"]}
    return out


def _row(prompt: str, line: str, kind: str, pair: int) -> dict:
    return {"lang": "en", "prompt": prompt, "text": "<think>" + line, "loss_from": len(prompt) + 1 + len("<think>"),
            "source": "blok240", "pair": pair, "kind": kind, "help": "úvodný úsek vybral riešič (vonkajšia pomoc)"}


def material_rows(n: int, seed0: int = SEED0, avoid: set | None = None) -> tuple[list[dict], dict]:
    """Pairs: a task and its twin differing only in the number (every other pair) or only in the polarity of the
    opening observation; the line of each is the verbatim span of its own prompt."""
    from evo.learning import skills
    avoid = avoid_prompts() if avoid is None else avoid
    rows, count, i = [], {"forms": {}, "depth": {}, "cislo": 0, "polarita": 0}, 0
    while len(rows) < n and i < 200 * n:
        fmt = FORMS[(len(rows) // 2) % len(FORMS)]
        it = skills.item("conflict", seed0 + i, fmt)
        i += 1
        if it["lang"] != "en" or it["prompt"] in avoid or (it.get("base_prompt") or "") in avoid:
            continue
        line = opening_line(it)
        if line is None:
            continue
        want = "cislo" if (len(rows) // 2) % 2 == 0 else "polarita"
        tw = {k: (p2, l2) for k, p2, l2 in twins(it["prompt"], line)}
        if want not in tw or tw[want][0] in avoid:
            continue
        pair = len(rows) // 2
        rows += [_row(it["prompt"], line, "zaklad", pair), _row(tw[want][0], tw[want][1], want, pair)]
        count[want] += 1
        count["forms"][fmt] = count["forms"].get(fmt, 0) + 1
        d = (it.get("feat") or {}).get("depth")
        count["depth"][d] = count["depth"].get(d, 0) + 1
    return rows[:n], count


def checks(rows: list[dict], avoid: set) -> dict:
    """Before any step: the material is only the opening line, never the gate's form, never a z014 task."""
    c = {}
    c["rows"] = len(rows) == POLICY["material"]["rows"]
    c["loss_only_on_the_line"] = all((r["prompt"] + "\n" + r["text"])[r["loss_from"]:] == r["text"][len("<think>"):]
                                     and OBS.fullmatch(r["text"][len("<think>"):]) for r in rows)
    c["the_line_is_a_verbatim_span_of_its_prompt"] = all(r["text"][len("<think>"):] + "." in r["prompt"] for r in rows)
    c["pairs_differ_only_in_number_or_polarity"] = all(
        rows[i]["pair"] == rows[i + 1]["pair"] and rows[i]["kind"] == "zaklad" and rows[i + 1]["kind"] in ("cislo", "polarita")
        and rows[i]["text"] != rows[i + 1]["text"] for i in range(0, len(rows) - 1, 2))
    c["no_rule_or_conclusion_in_material"] = not any(re.search(r"rule|so lamp|contradict", r["text"]) for r in rows)
    c["never_a_z014_or_lamp_task"] = not ({r["prompt"] for r in rows} & avoid)
    c["all_ok"] = all(c.values())
    return c


def trunk_with_block() -> dict:
    """The frozen trunk (copied into kept/, never deleted) with one new block on top; the edited core must give the very
    same output as the trunk (both residual branches of the new block start at zero)."""
    import shutil

    import torch

    from evo.engine.architecture_factory import build_model
    from nova import surgery
    src = "evo/lines/NOVA8-170M/NOVA8-170M-best.pt"
    if not Path(TRUNK).exists():
        shutil.copy(src, TRUNK)
    ck = torch.load(TRUNK, map_location="cpu", weights_only=False)
    out = {"trunk_step_1415000": ck.get("step") == 1415000}
    new = surgery.add_layer(ck)
    start = DIR / "start.pt"
    torch.save(new, start)
    m0, m1 = build_model(ck["config"]).eval(), build_model(new["config"]).eval()
    m0.load_state_dict(ck["model_state_dict"]); m1.load_state_dict(new["model_state_dict"])
    x = torch.randint(10, 16000, (2, 64))
    with torch.no_grad():
        d = float((m0(x)[0].float() - m1(x)[0].float()).abs().max())
    out.update({"same_output_at_start": d < 1e-4, "max_diff": d, "start_checkpoint": str(start),
                "new_block": len(new["config"]["pattern"]) - 1})
    return out


def opening_kind(it: dict, thought: str) -> str:
    """ok / zlé číslo / otočená polarita / iné (lamp not in the task, or no numbered line) - the opening line split."""
    m = OBS.search(thought or "")
    if not m:
        return "iné"
    k, L, s = int(m.group(1)), m.group(2).upper(), m.group(3).lower() == "on"
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    if 1 <= k <= len(facts) and facts[k - 1] == (L, s):
        return "ok"
    states = [f[1] for f in facts if f[0] == L]
    if states and s not in states:
        return "otočená polarita"
    return "zlé číslo" if states else "iné"


def step0_ok(trunk_lamps: dict, z014_170: dict) -> dict:
    """The trunk with the new block at zero must repeat the gate (229) and depth 0 (300, 297) item by item."""
    keys = tuple(k for k in ("d1/forma1", "d0/forma0", "d0/forma1", "d1/forma0") if k in z014_170)
    same = {k: trunk_lamps[k] == z014_170[k] for k in keys}
    return {"same": same, "ok": all(same.values()), "counts": {k: trunk_lamps[k].count("1") for k in keys}}


def sign_one(up: int, down: int) -> float:
    n = up + down
    return 1.0 if n == 0 else sum(math.comb(n, k) for k in range(up, n + 1)) / 2 ** n


def paired(a: str, b: str) -> dict:
    up = sum(x == "0" and y == "1" for x, y in zip(a, b)); down = sum(x == "1" and y == "0" for x, y in zip(a, b))
    return {"before": a.count("1"), "after": b.count("1"), "up": up, "down": down, "p": round(sign_one(up, down), 5)}


def verdict(trunk: dict, after: dict, v61_gate: str, key: str = "opening_forma1") -> dict:
    """trunk/after: {"d1/forma1": lamps, ..., key: 0/1 string of the opening line} - 240-3 decides on "opening_forma1"
    (d0 + d1 forma1), 240-4 on "opening:d1/forma1" alone."""
    op = paired(trunk[key], after[key])
    gate = paired(v61_gate, after["d1/forma1"])
    anchors = {k: paired(trunk[k], after[k]) for k in ("d1/forma0", "d0/forma0", "d0/forma1")}
    fell = [k for k, v in anchors.items() if v["before"] - v["after"] > 0.03 * len(trunk[k])]
    op_up = op["up"] > op["down"] and op["p"] < 0.05
    gate_up = gate["up"] > gate["down"] and gate["p"] < 0.05
    if fell or not op_up:
        outcome = "zlyhal"
    elif gate_up:
        outcome = "brana_presla"
    else:
        outcome = "blok_spravil_pracu"
    return {"outcome": outcome, "opening": op, "gate": gate, "anchors": anchors, "fell": fell}


KEYS = ("d1/forma1", "d1/forma0", "d0/forma0", "d0/forma1")


def _measure_cpu(ck: str, items: list[dict]) -> tuple[str, list[str]]:
    from evo.engine import abilities as A
    ds = json.load(open("evo/engine/evo_state.json"))["best_known"]["dataset"]
    e = A.measure_think(ck, f"{ds}/tokenizer.json", len(items), items=items, keep_thoughts=True, device="cpu") or {}
    return e.get("correct") or "", e.get("thoughts") or []


def probe(ck: str, sets: dict, measure=_measure_cpu) -> dict:
    """The lamps on the four z014 sets; the opening line on the unknown form (d0 + d1), split into its errors."""
    from collections import Counter
    out, op1, op0, kinds, exact = {}, "", "", Counter(), 0
    for k in KEYS:
        items = sets[k]
        correct, thoughts = measure(ck, items)
        out[k] = K.lamp_columns(items, thoughts, correct)["correct_hybrid"]
        ok = "".join(str(int(opening_ok(it, t))) for it, t in zip(items, thoughts))
        out[f"opening:{k}"] = ok
        if k.endswith("forma1"):
            op1 += ok
            for it, t in zip(items, thoughts):
                kinds[opening_kind(it, t)] += 1
                m, sp = OBS.search(t or ""), spans(it["prompt"])
                exact += bool(m and int(m.group(1)) in sp and m.group(0) == sp[int(m.group(1))].group(0))
        else:
            op0 += ok
    return {**out, "opening_forma1": op1, "opening_forma0": op0, "kinds_forma1": dict(kinds), "exact_span_forma1": exact}


def _log(rec: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    with (DIR / "beh.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), **rec}, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False)[:1500], flush=True)


def _train(start: str, out: str, stop: int, resume: bool, block: int) -> int:
    import subprocess
    import sys
    r = POLICY_3["recipe"]
    cmd = [sys.executable, "-m", "evo.learning.package_train", "--init", start, "--out", out, "--material",
           str(DIR / "material"), "--steps", str(r["steps_max"]), "--lr", r["lr"], "--batch", str(r["batch"]),
           "--full-block", str(block), "--bulk-dir", r["text_beside"], "--seed", "1"]
    cmd += ["--resume", out + ".resume"] if resume else []
    cmd += ["--pause-at", str(stop)] if stop < r["steps_max"] else []
    return subprocess.run(cmd).returncode


KEY4 = "opening:d1/forma1"
CONF = "evo/director/potvrdzovacia-sada-d1.json"


def confirm(start_ck: str, ck: str, outcome: str, measure=_measure_cpu) -> dict:
    """240-4: the confirmation set against step 0 of the same trunk - the opening line must rise paired (one-sided
    p < 0.05); after brana_presla the lamps too. One set, never drawn again."""
    d = json.loads(Path(CONF).read_text(encoding="utf-8"))
    if d["fingerprint"] != POLICY_4["confirmation"]["fingerprint"]:
        return {"ok": False, "why": "odtlačok sady nesedí"}
    items = d["items"]
    res = {}
    for name, c in (("krok0", start_ck), ("blok", ck)):
        correct, thoughts = measure(c, items)
        res[name] = {"lamps": K.lamp_columns(items, thoughts, correct)["correct_hybrid"],
                     "opening": "".join(str(int(opening_ok(it, t))) for it, t in zip(items, thoughts))}
    op = paired(res["krok0"]["opening"], res["blok"]["opening"])
    lm = paired(res["krok0"]["lamps"], res["blok"]["lamps"])
    ok = op["up"] > op["down"] and op["p"] < 0.05
    if outcome == "brana_presla":
        ok = ok and lm["up"] > lm["down"] and lm["p"] < 0.05
    return {"ok": ok, "opening": op, "lamps": lm, "fingerprint": d["fingerprint"]}


def start(sentence: str, measure=_measure_cpu, train=_train) -> str:
    """The run of 240-3 - only with the Creator's sentence. Step 0 first: the trunk with the new block at zero must repeat
    the gate and depth 0 and the known form item by item, or nothing learns. The first anchor fall stops the rest."""
    from evo.engine import zaznamnik as Z
    if not sentence.strip():
        return "bez vety Tvorcu"
    prep = json.loads((DIR / "prepare.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (DIR / "material" / "material.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    c = checks(rows, avoid_prompts())
    if prep.get("policy") not in (FP_2, FP_3, FP_4) or not prep["checks"].get("all_ok") or not c["all_ok"]:
        _log({"event": "refused", "why": "príprava alebo kontroly materiálu (strata len z riadku) neprešli", "checks": c})
        return "kontroly"
    sets = json.loads(Path(SETS).read_text(encoding="utf-8"))["sets"]
    z = json.loads(Path(GATE_V61).read_text(encoding="utf-8"))
    z170 = {k: z["170M"][k]["lamps"] for k in KEYS}
    v61_gate = z["v61"]["d1/forma1"]["lamps"]
    start_ck = prep["checks"]["start_checkpoint"]
    s0 = probe(start_ck, sets, measure)
    rep = step0_ok(s0, z170)
    _log({"event": "step0", "policy": FP_4, "repeat": rep, "opening_base_d1": s0[KEY4].count("1"),
          "opening_base_d0_reported": s0["opening:d0/forma1"].count("1"),
          "kinds_forma1": s0["kinds_forma1"], "exact_span_forma1": s0["exact_span_forma1"]})
    if not rep["ok"]:
        _log({"event": "stopped", "why": POLICY_3["step0"]["else"]})
        return "krok0"
    if "z015" not in {e["id"] for e in Z.entries()}:
        Z.add(POLICY_4["problem"], "blok240-4: jeden nový celý blok na zmrazenom kmeni 170M, úvodný riadok ako kópia úseku",
              "rozbor 119 (5.12): S 20 z 49 pod polovicou - prvý blok je prepis úvodného pozorovania; Tvorca: " + sentence,
              POLICY_4["decision"] + "; " + "; ".join(f"{k}: {v}" for k, v in POLICY_4["prediction"].items()),
              id="z015", fingerprint=FP_4)
    out = str(DIR / "blok240.pt")
    v = None
    for n, stop in enumerate(POLICY_3["recipe"]["probe_at"][1:]):
        rc = train(start_ck, out, stop, n > 0, prep["checks"]["new_block"])
        ck = out if stop == POLICY_3["recipe"]["steps_max"] else f"{out}.s{stop}.pt"
        if rc != 0 or not Path(ck).exists():
            _log({"event": "train_failed", "step": stop, "rc": rc})
            return "tréning"
        after = probe(ck, sets, measure)
        v = verdict({**s0}, after, v61_gate, KEY4)
        _log({"event": "probe", "step": stop, "verdict": v, "kinds_forma1": after["kinds_forma1"],
              "exact_span_forma1": after["exact_span_forma1"], "opening_forma0": after["opening_forma0"].count("1"),
              "opening_d0_forma1_reported": paired(s0["opening:d0/forma1"], after["opening:d0/forma1"])})
        if v["fell"]:
            _log({"event": "stopped", "step": stop, "why": "kotva klesla - prvý pokles zastavil zvyšok"})
            break
    outcome = v["outcome"]
    if outcome != "zlyhal" and not v["fell"]:                # the confirmation set - only now, never before
        conf = confirm(start_ck, out, outcome, measure)
        _log({"event": "confirmation", **conf})
        if not conf["ok"]:
            outcome = "zlyhal"
            v["outcome_note"] = "z014 prešla, potvrdzovacia sada nie - blok neprešiel"
    Z.close("z015", f"{outcome} | úvodný riadok {v['opening']} | brána {v['gate']} | kotvy {v['anchors']}",
            "pomohlo" if outcome == "brana_presla" else "nepomohlo",
            [] if outcome != "zlyhal" else ["blok240: úvodný riadok, jeden celý blok na kmeni 170M"])
    _log({"event": "end", "outcome": outcome, "champion": "v61 ostáva", "next": POLICY_3["outcomes"][outcome]})
    return outcome


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["policy", "prepare", "start"])
    ap.add_argument("--sentence", default="")
    a = ap.parse_args(argv)
    if a.cmd == "policy":
        print(json.dumps({"fingerprint": FP_3, **POLICY_3}, ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "prepare":
        DIR.mkdir(parents=True, exist_ok=True)
        avoid = avoid_prompts()
        rows, count = material_rows(POLICY["material"]["rows"], avoid=avoid)
        (DIR / "material").mkdir(exist_ok=True)
        (DIR / "material" / "material.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                         encoding="utf-8")
        c = checks(rows, avoid)
        c.update(trunk_with_block())
        c["all_ok"] = all(v for k, v in c.items() if k not in ("all_ok", "start_checkpoint", "new_block", "max_diff"))
        (DIR / "prepare.json").write_text(json.dumps({"policy": FP, "count": count, "checks": c}, ensure_ascii=False, indent=1))
        print(json.dumps({"policy": FP, "count": count, "checks": c}, ensure_ascii=False))
        return 0 if c["all_ok"] else 1
    if not a.sentence.strip():
        print("štart len s vetou Tvorcu napísanou po zapečatenej politike")
        return 2
    print("výsledok:", start(a.sentence))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
