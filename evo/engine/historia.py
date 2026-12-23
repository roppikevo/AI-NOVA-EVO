"""Vrstva 4 - História (patch 252; Tvorca 9.12 05:39: „Bez nich budeme stále riskovať nečistú atribúciu a opakovanie.“).

Strojová pamäť dohľadu na serveri (zdroj pravdy je server, nie projektové dokumenty). Iba pripisuje, nič nemaže.

    evo/director/historia/precommity.jsonl   predpoveď zapísaná PRED behom, s odtlačkom (pravidlo sa po výsledku nemení)
    evo/director/historia/behy.jsonl         každý beh: ktorý pre-commit, odtlačok sady, konfigurácia, výsledok
    evo/director/historia/sady.jsonl         odtlačky každej úlohy, ktorá už bola v meraní (žiadna sa nepoužije znova)
    evo/director/historia/rozhodnutia.jsonl  uzavreté otázky (Tvorca alebo automaticky podľa pre-commitu)

Tri strážcovia, každý vracia zoznam dôvodov (prázdny = smie sa):
  - opakovanie:  otázka, ktorá je uzavretá, sa znova neotvorí (ani s inou sadou, ani tretím behom);
  - atribúcia:   beh sa od svojho základu líši práve v jednej veci a tá je vopred pomenovaná v pre-commite;
  - sada:        žiadna úloha merania sa už nevyskytla v predchádzajúcom meraní ani v pamäti slučky.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

DIR = Path("evo/director/historia")
PRE = "precommity.jsonl"
BEHY = "behy.jsonl"
SADY = "sady.jsonl"
ROZ = "rozhodnutia.jsonl"

# Otázky, ktoré Tvorca uzavrel (8.12); bez Tvorcu sa neotvárajú.
UZAVRETE_TVORCOM = [
    ("medzera-zaveru", "Tvorca 8.12 15:42: meranie končí, tretí beh nebude"),
    ("hlbka-3", "Tvorca 8.12 10:56 a 20:00: hĺbku 3 neotvárať"),
    ("halucinacia-cisla", "Tvorca 8.12: uzavreté, do registra"),
    ("druha-volba-247", "Tvorca 8.12 10:56: mechanizmus končí, rozhodnutie 1"),
    ("d2-useknutie", "Tvorca 8.12 20:00: d2 neprešla"),
    ("trening-170m", "Tvorca 9.12 05:39: 170M netrénovať (brána 251 zatvorená)"),
]


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")


def _read(name: str) -> list[dict]:
    f = DIR / name
    if not f.exists():
        return []
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def _append(name: str, rec: dict) -> dict:
    DIR.mkdir(parents=True, exist_ok=True)
    with (DIR / name).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    return rec


def canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fp(obj) -> str:
    return hashlib.sha256(canon(obj).encode()).hexdigest()[:16]


def item_hash(prompt: str) -> str:
    """Ten istý odtlačok ako pamäť slučky (sha256(prompt)[:12])."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]


# ---------------------------------------------------------------- rozhodnutia (uzavreté otázky)

def seed_closed() -> int:
    """Zapíše uzavretia Tvorcu, ktoré ešte v registri nie sú. Vracia počet nových."""
    have = {r["otazka"] for r in _read(ROZ)}
    n = 0
    for q, why in UZAVRETE_TVORCOM:
        if q not in have:
            _append(ROZ, {"otazka": q, "stav": "zavreta", "kto": "tvorca", "preco": why, "kedy": _now()})
            n += 1
    return n


def closed() -> dict[str, dict]:
    """Posledný stav každej otázky; otvoriť ju smie len záznam kto=tvorca so stav=otvorena."""
    out: dict[str, dict] = {}
    for r in _read(ROZ):
        if r["stav"] == "zavreta":
            out[r["otazka"]] = r
        elif r["stav"] == "otvorena" and r.get("kto") == "tvorca":
            out.pop(r["otazka"], None)
    return out


def guard_repeat(otazka: str) -> list[str]:
    c = closed().get(otazka)
    return [f"opakovanie: otázka '{otazka}' je zavretá ({c['kto']}: {c['preco']})"] if c else []


# ---------------------------------------------------------------- pre-commit

REQUIRED = ("otazka", "zmena", "zaklad", "beh", "uspech", "kontrola", "koniec")


def precommit(otazka: str, zmena: str, zaklad: dict, beh: dict, uspech: dict, kontrola: dict,
              koniec: str = "jedno zlyhanie zavrie otázku; druhá sada a tretí beh nie sú", nastroj: str = "",
              zdroj: str = "dohlad", **extra) -> tuple[dict | None, list[str]]:
    """Zapíše pre-commit PRED behom. Odmietne ho (vráti None a dôvody), ak by porušil históriu.

    zaklad / beh: konfigurácia porovnávaných ramien, napr. {"vyber_zaciatku": False} / {"vyber_zaciatku": True}.
    uspech:   {"typ": "znamienko", "alfa": 0.05, "min_zmien": 0}  (viac získaných ako stratených a p < alfa)
    kontrola: {"trieda": "d0/forma1", "max_strata": 3}            (jadro samo na kontrolnej triede)
    """
    rec = {"otazka": otazka, "zmena": zmena, "zaklad": zaklad, "beh": beh, "uspech": uspech,
           "kontrola": kontrola, "koniec": koniec, "nastroj": nastroj, "zdroj": zdroj, **extra}
    why = guard_repeat(otazka) + guard_attribution(zmena, zaklad, beh) + _check_rule(uspech, kontrola)
    if je_170m(otazka):
        why += _check_170m(rec)
    if any(p["otazka"] == otazka and p.get("stav") != "zavreta" for p in open_precommits().values()):
        why.append(f"opakovanie: otázka '{otazka}' už má otvorený pre-commit")
    if why:
        return None, why
    rec["id"] = fp({**rec, "kedy": _now()})
    rec["odtlacok"] = _seal(rec)
    rec["kedy"] = _now()
    return _append(PRE, rec), []


def _seal(rec: dict) -> str:
    """Odtlačok celého pre-commitu (aj dôvodu, očakávania a vyvrátenia), bez id, času a samotného odtlačku."""
    return fp({k: v for k, v in rec.items() if k not in ("id", "kedy", "odtlacok")})


def _check_rule(uspech: dict, kontrola: dict) -> list[str]:
    out = []
    if uspech.get("typ") != "znamienko" or not 0 < float(uspech.get("alfa", 0)) <= 0.05:
        out.append("pre-commit: úspech musí byť párový znamienkový test s alfa <= 0,05")
    if "trieda" not in kontrola or "max_strata" not in kontrola:
        out.append("pre-commit: kontrola musí mať triedu a max_strata")
    return out


def guard_attribution(zmena: str, zaklad: dict, beh: dict) -> list[str]:
    """Čistá atribúcia: ramená sa líšia práve v jednom kľúči a ten je pomenovaná zmena."""
    keys = sorted(set(zaklad) | set(beh))
    diff = [k for k in keys if zaklad.get(k) != beh.get(k)]
    if len(diff) != 1:
        return [f"atribúcia: ramená sa líšia v {len(diff)} veciach {diff}, smie v jednej"]
    if diff[0] != zmena:
        return [f"atribúcia: líšia sa v '{diff[0]}', ale pomenovaná zmena je '{zmena}'"]
    return []


def precommits() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in _read(PRE):
        out[r["id"]] = r
    return out


def open_precommits() -> dict[str, dict]:
    done = {b["precommit"] for b in _read(BEHY) if b.get("precommit")}
    return {k: v for k, v in precommits().items() if k not in done}


# ---------------------------------------------------------------- predpisy (patch 258): prah má odtlačok

PREDPISY = "predpisy.jsonl"


def predpis(meno: str, pravidlo: dict, preco: str) -> dict:
    """Zapíše predpis (pravidlo úspechu a kontroly). Rovnaký predpis vráti bez zápisu. Zmena prahu je nový odtlačok
    a musí mať vetu, prečo sa menil - nie tichá úprava po výsledku."""
    seal = fp({"meno": meno, "pravidlo": pravidlo})
    cur = predpis_aktualny(meno)
    if cur and cur["odtlacok"] == seal:
        return cur
    if not str(preco or "").strip():
        raise ValueError(f"predpis '{meno}': zápis alebo zmena potrebuje vetu, prečo")
    return _append(PREDPISY, {"meno": meno, "pravidlo": pravidlo, "odtlacok": seal, "preco": preco.strip(),
                              "predtym": cur["odtlacok"] if cur else None, "kedy": _now()})


def predpis_aktualny(meno: str) -> dict | None:
    out = None
    for r in _read(PREDPISY):
        if r["meno"] == meno:
            out = r
    return out


def predpis_podla(odtlacok: str) -> dict | None:
    return next((r for r in _read(PREDPISY) if r["odtlacok"] == odtlacok), None)


def precommit_balik(otazka: str, zmena: str, zaklad: dict, beh: dict, predpis_odtlacok: str, ocakava: str,
                    vyvrati: str, **extra) -> tuple[dict | None, list[str]]:
    """Pre-commit balíka: štyri vety pred štartom (jedna zmena, očakávanie, čo beh vyvráti, otázka otvorená) a predpis
    s odtlačkom, z ktorého sa pravidlo prevezme. Bez niektorej z nich: „chýba pre-commit“."""
    why = []
    pr = predpis_podla(predpis_odtlacok)
    if pr is None:
        why.append("chýba pre-commit: predpis s odtlačkom neexistuje")
    for k, v in (("čo sa očakáva", ocakava), ("čo beh vyvráti", vyvrati), ("jedna zmena", zmena)):
        if not str(v or "").strip():
            why.append(f"chýba pre-commit: chýba veta '{k}'")
    if why:
        return None, why
    return precommit(otazka, zmena, zaklad, beh, uspech=pr["pravidlo"]["uspech"], kontrola=pr["pravidlo"]["kontrola"],
                     predpis=predpis_odtlacok, ocakava=ocakava, vyvrati=vyvrati, **extra)


def pust(pc_id: str, items: list[dict], validacia: dict) -> tuple[dict | None, list[str]]:
    """Validácia pred štartom: otvorený pre-commit, zhodný predpis, nová sada bez duplicít a bez prieniku s registrom,
    nástroj presne 20/20 a 0/20. Neprejdený nástroj otázku zavrie. Odmietnutý štart nezapíše nič do merania."""
    pc = open_precommits().get(pc_id)
    if pc is None:
        return None, ["pre-commit neexistuje alebo už nie je otvorený"]
    why = guard_repeat(pc["otazka"]) + guard_set(items)
    if _seal(pc) != pc["odtlacok"]:
        why.append("pre-commit bol po zápise zmenený")
    if pc.get("predpis"):
        pr = predpis_podla(pc["predpis"])
        if pr is None or pr["pravidlo"] != {"uspech": pc["uspech"], "kontrola": pc["kontrola"]}:
            why.append("pravidlo pre-commitu sa nezhoduje s predpisom (odtlačok)")
        cur = predpis_aktualny(pr["meno"]) if pr else None
        if cur and cur["odtlacok"] != pc["predpis"]:
            why.append(f"predpis '{pr['meno']}' sa medzitým zmenil - treba nový pre-commit")
    if je_170m(pc["otazka"]):
        why += _check_170m(pc)
    if why:
        return None, why
    if not (validacia.get("n") == 20 and validacia.get("kanarik") == 20 and validacia.get("paka") == 0):
        close_run(pc_id, f"{pc_id}:validacia", register_set(f"{pc_id}:validacia-neplatna", items),
                  {"hlavna": {"up": 0, "down": 0, "p": 1.0}, "kontrola": {"pred": 0, "po": 0}, "nastroj_platny": False,
                   "validacia": validacia})
        return None, [f"nástroj {validacia.get('kanarik')}/20 a {validacia.get('paka')}/20 - počty sa neuznajú, beh sa neopakuje"]
    sfp = register_set(f"{pc_id}", items)
    return _append(POVOLENIA, {"precommit": pc_id, "sada": sfp, "validacia": validacia, "kedy": _now()}), []


# ---------------------------------------------------------------- brána tréningu 170M (patch 257, Tvorca 9.12 21:26)

OTAZKA_170M = "trening-170m"
ZMENY_170M = ("recept", "material", "postup")
STARA_BRANA = ("T1_sudca", "T2_kotvy", "T3_text", "T4_hlbka0", "T5_hlbka1", "T6_overovac", "batéria sudcu", "kotvy proti v61")
POVOLENIA = "povolenia.jsonl"


def je_170m(otazka) -> bool:
    """Patch 262: otázky cyklu obnovy (obnova:<základ>:<hypotéza>) sú tréning 170M - platí pre ne celá brána, smú bežať
    len kým je trening-170m otvorená Tvorcom; ich zlyhanie zavrie len ich vlastnú otázku."""
    return otazka == OTAZKA_170M or str(otazka or "").startswith("obnova:")


def _check_170m(rec: dict) -> list[str]:
    """Body 2-5 Tvorcu: nový dôvod (nie stará brána), jedna zmena z troch druhov, očakávanie a vyvrátenie vopred,
    nie opakovanie vyvrátenej hypotézy bez nového dôvodu."""
    out = []
    if rec.get("otazka") != OTAZKA_170M and OTAZKA_170M in closed():
        out.append("170M bod 1: cyklus obnovy smie trénovať len kým je trening-170m otvorená Tvorcom")
    dovod = str(rec.get("dovod_novy") or "").strip()
    if not dovod:
        out.append("170M bod 2: chýba nový dôvod")
    elif any(x.lower() in dovod.lower() for x in STARA_BRANA):
        out.append("170M bod 2: dôvod je stará brána (batéria sudcu a kotvy pred tréningom) - tá sa neopakuje")
    if not rec.get("predpis"):
        out.append("170M bod 4: chýba pre-commit balíka (predpis s odtlačkom) - použi precommit_balik")
    if rec["zmena"] not in ZMENY_170M:
        out.append(f"170M bod 3: zmena musí byť práve jedna z {ZMENY_170M}, nie '{rec['zmena']}'")
    if any(x in dovod.lower() for x in ("rotáci", "rotaci", "d1/forma", "overovač", "overovac")):
        from evo.engine import certifikacia as C
        if not C.rotacia_certifikovana():
            out.append("170M bod 2: dôvod stojí na výsledku rotácie, ktorá nie je v platnom certifikáte (S13)")
    for k, bod in (("ocakava", "čo sa očakáva"), ("vyvrati", "čo beh vyvráti")):
        if not str(rec.get(k) or "").strip():
            out.append(f"170M bod 4: pre-commit nemá '{bod}'")
    for b in _read(BEHY):
        if je_170m(b.get("otazka")) and b.get("verdikt") in ("zlyhanie", "neplatne"):
            old = precommits().get(b.get("precommit"), {})
            if old.get("beh") == rec["beh"] and str(old.get("dovod_novy") or "").strip() == dovod:
                out.append(f"170M bod 5: opakovanie vyvrátenej hypotézy (pre-commit {b['precommit']}) bez nového dôvodu")
    return out


def reopen(otazka: str, veta: str) -> dict:
    """Znovuotvorenie zavretej otázky - len na výslovnú vetu Tvorcu (bod 1). Veta sa zapíše doslova."""
    if not veta.strip():
        raise ValueError("znovuotvorenie potrebuje doslovnú vetu Tvorcu")
    return _append(ROZ, {"otazka": otazka, "stav": "otvorena", "kto": "tvorca", "preco": veta.strip(), "kedy": _now()})


def povol_170m(pc_id: str, items: list[dict], validacia: dict) -> tuple[dict | None, list[str]]:
    """Body 6-8: nová sada bez jedinej opakovanej úlohy a nástroj presne 20/20 a 0/20 (vrstva 2, `pust`)."""
    pc = open_precommits().get(pc_id)
    if pc is None or not je_170m(pc["otazka"]):
        return None, ["170M bod 8: pre-commit neexistuje, nie je otvorený, alebo nie je pre tréning 170M"]
    ok, why = pust(pc_id, items, validacia)
    return ok, [("170M bod 7: " + w) if w.startswith("nástroj") else w for w in why]


def pust_170m() -> list[str]:
    """Prázdny zoznam = tréning z kmeňa 170M smie bežať. Inak dôvody (jeden stačí na odmietnutie)."""
    why = guard_repeat(OTAZKA_170M)
    if why:
        return [f"170M bod 1: {why[0]} - otvoriť ju môže len Tvorca"]
    pcs = [p for p in open_precommits().values() if je_170m(p["otazka"])]
    if not pcs:
        return ["170M bod 4: chýba otvorený pre-commit zapísaný pred štartom"]
    pc = pcs[-1]
    if _seal(pc) != pc["odtlacok"]:
        return ["170M bod 4: pre-commit bol po zápise zmenený"]
    why = _check_170m(pc) + guard_attribution(pc["zmena"], pc["zaklad"], pc["beh"])
    if why:
        return why
    if not any(r["precommit"] == pc["id"] for r in _read(POVOLENIA)):
        return ["170M body 6-8: história ešte nepustila - chýba nová sada a validácia nástroja 20/20 a 0/20"]
    if CERTIFIKAT_KONTROLA:
        from evo.engine import certifikacia as C
        why = C.platny()
        if why:
            return ["balík: " + w for w in why]
    return []


CERTIFIKAT_KONTROLA = True   # patch 258: veľké jadro len s platným certifikátom balíka (S1-S12)


# ---------------------------------------------------------------- sady

def seen_items(extra: set | None = None) -> set:
    out = set(extra or ())
    for r in _read(SADY):
        out.update(r["ulohy"])
    return out


def guard_set(items: list[dict], extra_seen: set | None = None) -> list[str]:
    hs = [item_hash(it["prompt"]) for it in items]
    if len(set(hs)) != len(hs):
        return [f"sada: {len(hs) - len(set(hs))} duplicitných úloh v sade"]
    bad = sum(h in seen_items(extra_seen) for h in hs)
    return [f"sada: {bad} úloh už bolo v predchádzajúcom meraní"] if bad else []


def register_set(run: str, items: list[dict]) -> str:
    hs = sorted(item_hash(it["prompt"]) for it in items)
    sfp = fp(hs)
    _append(SADY, {"beh": run, "sada": sfp, "n": len(hs), "ulohy": hs, "kedy": _now()})
    return sfp


# ---------------------------------------------------------------- uzavretie behu podľa pre-commitu

def decide(pc: dict, vysledok: dict) -> dict:
    """Rozhodnutie je automatické z pre-commitu (žiadna nová debata). vysledok:
    {"hlavna": {"up", "down", "p"}, "kontrola": {"pred", "po"}, "nastroj_platny": bool}"""
    if not vysledok.get("nastroj_platny", False):
        return {"verdikt": "neplatne", "preco": "nástroj neprešiel validáciou - počty neplatia, beh sa neopakuje"}
    h, u = vysledok["hlavna"], pc["uspech"]
    ok = h["up"] > h["down"] and h["p"] < float(u["alfa"]) and (h["up"] + h["down"]) >= int(u.get("min_zmien", 0))
    k = vysledok["kontrola"]
    strata = k["strata"] if "strata" in k else k["pred"] - k["po"]
    kontrola_ok = strata <= int(pc["kontrola"]["max_strata"])
    if ok and kontrola_ok:
        return {"verdikt": "uspech", "preco": f"+{h['up']}/-{h['down']} p={h['p']}; kontrola strata {strata}"}
    preco = []
    if not ok:
        preco.append(f"hlavná +{h['up']}/-{h['down']} p={h['p']} nesplnila pravidlo")
    if not kontrola_ok:
        preco.append(f"kontrola stratila {strata} > {pc['kontrola']['max_strata']}")
    return {"verdikt": "zlyhanie", "preco": "; ".join(preco)}


def close_run(pc_id: str, run: str, set_fp: str, vysledok: dict) -> dict:
    pc = precommits().get(pc_id)
    if pc is None:
        raise ValueError(f"pre-commit {pc_id} neexistuje")
    if pc_id not in open_precommits():
        raise ValueError(f"pre-commit {pc_id} už bol uzavretý - druhý beh na ten istý pre-commit nie je")
    if _seal(pc) != pc["odtlacok"]:
        raise ValueError("pre-commit bol po zápise zmenený (odtlačok nesedí)")
    d = decide(pc, vysledok)
    rec = _append(BEHY, {"beh": run, "precommit": pc_id, "otazka": pc["otazka"], "zmena": pc["zmena"],
                         "sada": set_fp, "vysledok": vysledok, **d, "kedy": _now()})
    if d["verdikt"] in ("zlyhanie", "neplatne"):
        _append(ROZ, {"otazka": pc["otazka"], "stav": "zavreta", "kto": "dohlad",
                      "preco": f"pre-commit {pc_id}: {d['verdikt']} - {d['preco']}", "kedy": _now()})
    return rec


def log_run(run: str, druh: str, set_fp: str, vysledok: dict, poznamka: str = "") -> dict:
    """Opakované meranie bez otázky (napr. nočný beh) - len do histórie behov."""
    return _append(BEHY, {"beh": run, "druh": druh, "sada": set_fp, "vysledok": vysledok,
                          "poznamka": poznamka, "kedy": _now()})


def summary() -> dict:
    return {"precommity": len(_read(PRE)), "otvorene": len(open_precommits()), "behy": len(_read(BEHY)),
            "sady": len(_read(SADY)), "ulohy_videne": len(seen_items()), "zavrete_otazky": sorted(closed())}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Vrstva 4 - História")
    ap.add_argument("--stav", action="store_true", help="súhrn registrov")
    ap.add_argument("--zasej", action="store_true", help="zapíš uzavretia Tvorcu, ktoré v registri chýbajú")
    ap.add_argument("--otvor", default="", help="otázka na znovuotvorenie (len na doslovnú vetu Tvorcu)")
    ap.add_argument("--veta", default="", help="doslovná veta Tvorcu")
    ap.add_argument("--brana-170m", action="store_true", help="smie tréning 170M bežať? (dôvody)")
    a = ap.parse_args(argv)
    if a.otvor:
        print(reopen(a.otvor, a.veta))
    if a.brana_170m:
        print("brána 170M:", pust_170m() or "pustí")
    if a.zasej:
        print("nových uzavretí:", seed_closed())
    print(json.dumps(summary(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
