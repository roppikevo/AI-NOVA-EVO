"""Patch 230 (the Creator 28.11 18:37): the notebook of self-improvement - every change of the mechanism written down
under the problem it was meant to solve, with the reason, what was expected BEFORE it ran, what really happened (also
when it made things worse) and the paths it closed, so that the next step is chosen after reading it.

Why: the runs since 25.11 were decided by the Creator and kept only in documents (`nova-beh-tried-politika.md`,
`nova-vysledky-2026-11-26.md`, ...). The director's registers (`problems.json`, `register_mechanism.jsonl`) know the
recipes, not why a path was taken or closed. A study of recursive self-improvement (Google, 11/2026) reports that a
notebook WITH reasons and outcomes is what carries what was learnt to the next step and the next core; a list of
problems alone does much less.

Rules:
- an entry needs the problem, the change, the reason and the expectation before it can be written (no reason, no
  entry); the outcome comes later and never replaces the expectation;
- the file is append-only: a later line with the same id adds the outcome; nothing is ever deleted or rewritten;
- `before(problem, change)` is what is read before a new step: every earlier entry on the problem and the closed
  paths; a change that is a closed path is refused with the entry that closed it;
- it decides nothing about weights, the judge or the probe; it is memory, read by whoever proposes the next step.

    python -m evo.engine.zaznamnik                 # the notebook as text
    python -m evo.engine.zaznamnik backfill        # the documented steps since 25.11, once
    python -m evo.engine.zaznamnik before --problem "<problem>" --change "<change>"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

PATH = Path("evo/director/zaznamnik.jsonl")
NEEDS = ("problem", "change", "why", "expected")
VERDICTS = ("pomohlo", "nepomohlo", "zhoršilo", "neplatné", "otvorené")   # neplatné: the test did not test it


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def _lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _append(rec: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def entries(path: Path = PATH) -> list[dict]:
    """Every entry with its outcome folded in (the first line is the expectation, later lines only add)."""
    by: dict[str, dict] = {}
    for r in _lines(path):
        i = r.get("id")
        if not i:
            continue
        if i not in by:
            by[i] = dict(r)
        else:
            for k, v in r.items():
                if k in ("id", "problem", "change", "why", "expected"):
                    continue                                  # what was expected before is never overwritten
                if k == "closes":
                    by[i]["closes"] = list(dict.fromkeys(by[i].get("closes", []) + list(v)))
                else:
                    by[i][k] = v
    return list(by.values())


def add(problem: str, change: str, why: str, expected: str, path: Path = PATH, **more) -> str:
    """A new step written down before it runs. Refused without the problem, the change, the reason and the
    expectation, and refused when the change is a path an earlier entry closed."""
    rec = {"problem": problem, "change": change, "why": why, "expected": expected}
    missing = [k for k in NEEDS if not str(rec[k] or "").strip()]
    if missing:
        raise ValueError(f"záznam bez: {', '.join(missing)}")
    b = before(problem, change, path)
    if b["refuse"]:
        raise ValueError(b["refuse"])
    i = more.pop("id", None) or f"z{len(entries(path)) + 1:03d}"
    if any(e["id"] == i for e in entries(path)):
        raise ValueError(f"záznam {i} už existuje")
    _append({"id": i, "date": more.pop("date", time.strftime("%Y-%m-%d %H:%M")), **rec, "verdict": "otvorené",
             **more}, path)
    return i


def close(i: str, actual: str, verdict: str, closes: list[str] | None = None, path: Path = PATH, **more) -> None:
    """The outcome of a step: what really happened (also when it made things worse) and the paths it closed."""
    if verdict not in VERDICTS[:4]:
        raise ValueError(f"verdikt je jeden z {VERDICTS[:4]}")
    if not str(actual or "").strip():
        raise ValueError("výsledok bez textu")
    if not any(e["id"] == i for e in entries(path)):
        raise ValueError(f"záznam {i} neexistuje")
    _append({"id": i, "closed_at": more.pop("date", time.strftime("%Y-%m-%d %H:%M")), "actual": actual,
             "verdict": verdict, "closes": list(closes or []), **more}, path)


def before(problem: str, change: str, path: Path = PATH) -> dict:
    """What has to be read before a step: earlier entries on the problem, every closed path, and a refusal when the
    change is one of the closed paths (the same words, ignoring case and spacing)."""
    es = entries(path)
    closed = {_norm(c): e["id"] for e in es for c in e.get("closes", [])}
    hit = closed.get(_norm(change))
    return {"tried": [e for e in es if _norm(e["problem"]) == _norm(problem)],
            "closed": sorted(closed), "refuse": f"uzavretá cesta (záznam {hit}): {change}" if hit else None}


def text(path: Path = PATH) -> list[str]:
    L = ["Záznamník sebazdokonaľovania:"]
    for e in entries(path):
        L.append(f"  [{e['id']} {e.get('verdict')}] {e['problem']} | zmena: {e['change']}")
        L.append(f"      prečo: {e['why']}")
        L.append(f"      čakalo sa: {e['expected']}")
        if e.get("actual"):
            L.append(f"      stalo sa: {e['actual']}")
        if e.get("closes"):
            L.append(f"      uzavreté: {'; '.join(e['closes'])}")
    return L


# The documented steps since 25.11 (the Creator's words and the measured numbers, nova-beh-tried-politika.md and
# nova-vysledky-2026-11-26.md); written once by `backfill`, never again.
D1, D0 = "hĺbka 1 s jednou zmenou stavu bez straty hĺbky 0", "záväzok dvojice: výslovné indexy rozporu"
BACKFILL = [
    {"id": "z001", "date": "2026-11-25 18:37", "problem": D1, "change": "zaklad a jemny: čistá hĺbka 1, celé jadro (224-1)",
     "why": "trieda chyby ako jednotka učenia, zapečatená politika pred zväčšením jadra",
     "expected": "hĺbka 1 stúpne, kotvy (hĺbka 0, deduction, recall/form) neklesnú o viac ako 3 body",
     "actual": "hĺbka 1 0,555 -> 0,639 (zaklad), hĺbka 0 0,675 -> 0,585 pri lr 1e-4 aj 5e-5", "verdict": "zhoršilo",
     "closes": ["čistá hĺbka 1 cez celé jadro"], "fingerprint": "4f313a759b3c963a"},
    {"id": "z002", "date": "2026-11-26 15:57", "problem": D1, "change": "mix: 4/5 hĺbka 1 + 1/5 hĺbka 0 (224-2)",
     "why": "čistá hĺbka 1 prepisuje suseda; iný lr by to zopakoval, mení sa zmes",
     "expected": "hĺbka 1 stúpne a hĺbka 0 neklesne o viac ako 3 body",
     "actual": "hĺbka 1 0,587 (n. s.), hĺbka 0 0,630 (-4,5, p 0,011) po 1000 krokoch", "verdict": "zhoršilo",
     "closes": ["mix"], "fingerprint": "ee2fadbfb958feae"},
    {"id": "z003", "date": "2026-11-26 18:00", "problem": D1, "change": "A-GEM: projekcia na pamäť hĺbky 0 (224-4)",
     "why": "krok, ktorý by zvýšil stratu hĺbky 0, sa oreže",
     "expected": "hĺbka 1 stúpne, hĺbka 0 neklesne o viac ako 3 body",
     "actual": "orezaných 279 z 500 krokov, hĺbka 0 0,635 (-4, p 0,038)", "verdict": "zhoršilo",
     "closes": ["A-GEM"], "fingerprint": "2ebf2fcccb739039"},
    {"id": "z004", "date": "2026-11-26 18:38", "problem": D1, "change": "obchádzka: zmrazený kmeň, prídavok na poslednom bloku, hodnosť 4 a 16 (224-3, 224-5)",
     "why": "zmrazený kmeň udrží hĺbku 0; hodnosť 4 raz zdvihnutá na 16",
     "expected": "kotvy držia a hĺbka 1 sa pohne",
     "actual": "kotvy držali, hĺbka 1 0,581 (n. s.) pri oboch; pohli sa len odvodené fakty (80 -> 95), výslovné čísla 53 -> 54",
     "verdict": "nepomohlo",
     "closes": ["hodnosť 4", "hodnosť 16 na hĺbke 1", "hodnosť 32", "väčšie jadro ako útek z protirečenia"],
     "fingerprint": "ff8ea55b1c800366 / 87797e7b01dcf0d4"},
    {"id": "z005", "date": "2026-11-27 14:42", "problem": D1, "change": "pripojená veta „rozpor: x a y.“ za </think>",
     "why": "skúška, či by odpoveď čítala výslovnú dvojicu, keby ju model napísal",
     "expected": "sonda sa pohne bez zmeny váh",
     "actual": "hĺbka 0 135 -> 149, hĺbka 1 86 -> 79: na hĺbke 1 škodí, lebo čísla sú častejšie zlé",
     "verdict": "nepomohlo", "closes": ["pripojená veta „rozpor: x a y.“ ako politika"]},
    {"id": "z006", "date": "2026-11-28 13:18", "problem": D1, "change": "d0 s hranicou 0,80, d1 ako kotva",
     "why": "návrh behu pre skúšku B, keď mapa vstupov nenašla inú triedu",
     "expected": "d0 z 0,675 aspoň na 0,73 párovo, d1 a deduction neklesnú o viac ako 3 body", "actual": "zamietnuté Tvorcom pred behom: zdvihnúť hranicu po neúspechu je nová politika; "
                                 "d1 (0,476) nie je kotva", "verdict": "nepomohlo",
     "closes": ["d0 na 0,80", "d1 ako kotva", "hĺbka 2 a 3 na v61", "siedmy recept na hĺbku"]},
    {"id": "z007", "date": "2026-11-28 13:27", "problem": D0, "change": "zavazok-r16: strata len na vete záväzku po vlastnej stope v61 (229)",
     "why": "odpoveď sa zhoduje s vlastnými číslami pri 63 zo 198 úloh, s faktami pri 131 zo 176; chýba krok, ktorý "
            "zapíše správne indexy a z ktorého sa odpoveď dá čítať",
     "expected": "výslovne správne indexy na d0 párovo stúpnu a aspoň na 100 z 200 (dnes 80); sonda d0 a deduction "
                 "neklesnú o viac ako 3 body; inak projekt končí",
     "fingerprint": "c5288ba93164d131"},
]


def backfill(path: Path = PATH) -> int:
    """The documented steps, once (an existing notebook is never rewritten)."""
    if entries(path):
        return 0
    for e in BACKFILL:
        e = dict(e)
        out = {k: e.pop(k) for k in ("actual", "verdict", "closes") if k in e}
        add(path=path, **e)
        if out.get("actual"):
            close(e["id"], out["actual"], out["verdict"], out.get("closes"), path=path, date=e["date"])
    return len(BACKFILL)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="text", choices=["text", "backfill", "before"])
    ap.add_argument("--problem", default="")
    ap.add_argument("--change", default="")
    a = ap.parse_args(argv)
    if a.cmd == "backfill":
        print(f"zapísaných {backfill()}")
    elif a.cmd == "before":
        b = before(a.problem, a.change)
        print(json.dumps({"tried": [e["id"] for e in b["tried"]], "closed": b["closed"], "refuse": b["refuse"]},
                         ensure_ascii=False, indent=1))
        return 1 if b["refuse"] else 0
    print("\n".join(text()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
