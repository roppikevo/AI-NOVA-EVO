"""Brána 170M (Tvorca 8.12 21:45): „Jadro 170M sa netrénuje, pokiaľ neprejde všetkými testami a sondami.“

Každý tréning so štartom z kmeňa 170M je odmietnutý, kým evo/director/brana-170m.json nemá všetky skúšky TESTS
so stavom „prešiel“. Skúšky a hranice: claude/nova-brana-170m.md (projekt).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

FILE = Path("evo/director/brana-170m.json")
TESTS = ("T1_sudca", "T2_kotvy", "T3_text", "T4_hlbka0", "T5_hlbka1", "T6_overovac")


def load(path: Path = FILE) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"testy": {}}


def allowed(path: Path = FILE) -> bool:
    t = load(path).get("testy", {})
    return all((t.get(k) or {}).get("presiel") is True for k in TESTS)


def is_trunk(init) -> bool:
    return "170M" in str(init or "")


def guard(init, path: Path = FILE) -> None:
    """Patch 257 (Tvorca 9.12 21:26): stará brána (batéria sudcu a kotvy pred tréningom) sa neopakuje. Tréning z kmeňa
    170M pustí len história: otázka otvorená Tvorcom, nový dôvod, jedna zmena, pre-commit vopred, nie opakovanie,
    nová sada, nástroj 20/20 a 0/20 a zápis povolenia. Jeden nesplnený bod beh odmietne."""
    if not is_trunk(init):
        return
    from evo.engine import historia as H
    why = H.pust_170m()
    if why:
        raise SystemExit("brána 170M (história): " + "; ".join(why))


def record(test: str, presiel: bool, detail: dict, path: Path = FILE) -> dict:
    assert test in TESTS
    d = load(path)
    d.setdefault("testy", {})[test] = {"presiel": bool(presiel), "kedy": time.strftime("%Y-%m-%d %H:%M"), **detail}
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return d
