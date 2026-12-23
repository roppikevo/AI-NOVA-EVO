"""Časť 3 balíka - Prieskum (patch 258). Jedna hypotéza na otvorenú otázku, s vyvracateľnou vetou, odlišná od
vyvrátených. Nepíše pre zatvorenú triedu a nerozhoduje, že sa trénuje - len zapisuje návrh do registra nápadov.
Vzory zlyhaní sa zapisujú do registra vzorov."""
from __future__ import annotations

import re

from evo.engine import historia as H

NAPADY = "napady.jsonl"
VZORY = "vzory.jsonl"


def _norm(t: str) -> str:
    return re.sub(r"\W+", " ", str(t or "").lower()).strip()


def stav_napadov() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in H._read(NAPADY):
        if "oznacenie" in r:
            if r["id"] in out:
                out[r["id"]] = {**out[r["id"]], "stav": r["oznacenie"], "preco_stav": r.get("preco", "")}
        else:
            out[r["id"]] = r
    return out


def vyvratene(otazka: str) -> set[str]:
    out = {_norm(n["hypoteza"]) for n in stav_napadov().values() if n["otazka"] == otazka and n["stav"] == "vyvratena"}
    pcs = H.precommits()
    for b in H._read(H.BEHY):
        if b.get("otazka") == otazka and b.get("verdikt") in ("zlyhanie", "neplatne"):
            pc = pcs.get(b.get("precommit"), {})
            if pc.get("hypoteza"):
                out.add(_norm(pc["hypoteza"]))
    return out


def navrh(otazka: str, hypoteza: str, zmena: str, vyvrati: str, zdroj: str, dovod_novy: str = "") -> tuple[dict | None, list[str]]:
    why = H.guard_repeat(otazka)
    if not str(hypoteza or "").strip():
        why.append("prieskum: chýba hypotéza")
    if not str(vyvrati or "").strip():
        why.append("prieskum: chýba veta, čo by hypotézu vyvrátilo")
    if not str(zmena or "").strip():
        why.append("prieskum: chýba jedna zmena")
    if _norm(hypoteza) in vyvratene(otazka) and not str(dovod_novy).strip():
        why.append("prieskum: opakovanie vyvrátenej hypotézy bez nového dôvodu")
    if any(n["otazka"] == otazka and n["stav"] == "navrh" for n in stav_napadov().values()):
        why.append("prieskum: otázka už má otvorený návrh (jedna hypotéza na otvorenú otázku)")
    if why:
        return None, why
    rec = {"otazka": otazka, "hypoteza": hypoteza.strip(), "zmena": zmena.strip(), "vyvrati": vyvrati.strip(),
           "zdroj": zdroj, "dovod_novy": dovod_novy, "stav": "navrh", "kedy": H._now()}
    rec["id"] = H.fp(rec)
    return H._append(NAPADY, rec), []


def oznac(napad_id: str, stav: str, preco: str) -> dict:
    """Nič sa nemaže: návrh sa len označí (vyvratena / prijata do pre-commitu / neplatny)."""
    assert stav in ("vyvratena", "v_precommite", "neplatny")
    return H._append(NAPADY, {"id": napad_id, "oznacenie": stav, "preco": preco, "kedy": H._now()})


def vzor(popis: str, trieda: str, priklady: list[str], zdroj: str) -> dict:
    return H._append(VZORY, {"popis": popis, "trieda": trieda, "priklady": priklady[:20], "zdroj": zdroj,
                             "kedy": H._now()})
