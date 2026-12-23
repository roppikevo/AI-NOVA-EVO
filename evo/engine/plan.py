"""Vykonávač plánu Tvorcu - krok A, tieň (patch 260; Tvorca 12.12 18:55 „mozes teraz spustit fazu jedna“).

Návrh, ktorý Tvorca poslal 12.12 17:52: dohľad pustí len to, čo je v jeho vete alebo v jeho pláne, inak stojí.
Plán má konečný počet krokov, ďalší krok ide len po PRESIEL predchádzajúceho, pád / neplatný certifikát / koniec
plánu = STOP a správa Tvorcovi, žiadna náhrada. Číslo ani prah sa nemení. Kópia sa sama nestane vyzývateľom.

Krok A nič nespúšťa. Vie:
  - rozložiť doslovný text plánu na kroky (typ, štartovacia podmienka, jedna zmena, pravidlo, zamknuté čísla);
    vetu, ktorej nerozumie, nehádá - plán odmietne („treba presnejší zápis“);
  - prijať plán len ako doslovný text Tvorcu (súbor plan-*.txt v inboxe agenta). Záznam s poznámkou
    „znenie navrhol Claude, Tvorca: Súhlasím“ plán ani zmenu neotvára;
  - odmietnuť plán, ktorý obchádza krok, ktorý padol v pláne, na ktorý sa odvoláva;
  - spätne prehrať udalosti plánu z `historia/plany.jsonl` a povedať, čo by prísny vykonávač urobil.

    python -m evo.engine.plan --tien              # prehrá všetky plány, zapíše historia/plan_tien.jsonl
    python -m evo.engine.plan --rozloz subor.txt  # ukáže, ako text plánu rozumie (nič nezapíše)
    python -m evo.engine.plan --prijmi            # prijme plan-*.txt z ~/nova-agent/inbox (len zápis, nič nespustí)
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from evo.engine import historia as H

PLANY = "plany.jsonl"
TIEN = "plan_tien.jsonl"
INBOX = Path.home() / "nova-agent" / "inbox"
ZDROJ_SUBOR = "subor-tvorcu"
TYPY = {"tréning": "trening", "trening": "trening", "batéria": "bateria", "bateria": "bateria",
        "meranie": "meranie", "zber": "zber"}
NIE_DOSLOVNE = ("navrhol claude", "znenie navrhol", "navrhol dohľad", "navrhol dohlad", "navrhla claude")
AKCIE = ("trening_kopie", "bateria", "meranie", "zber", "stop", "sprava")       # nič iné vykonávač nesmie
ZAKAZANE_AKCIE = ("vyzyvatel", "sampion", "nahrada", "pivot", "otvor_triedu", "zmen_prah")

_NUM = re.compile(r"(?<![\w\-.,])(\d{1,3}(?:[  ]\d{3})+|\d+)(?:,(\d+))?(?![\w\-])")
_KROK = re.compile(r"(?m)^[ \t]*Krok[ \t]+(\d+)\.[ \t]*")


def cisla(text: str) -> list:
    """Všetky čísla v texte (18 000 -> 18000, 0,05 -> 0.05). Mená ako 170m-mix-1, S13 či fe223940 sa nerátajú."""
    out = []
    for m in _NUM.finditer(text):
        whole = m.group(1).replace(" ", "").replace(" ", "")
        v = float(whole + ("." + m.group(2) if m.group(2) else ""))
        out.append(int(v) if v.is_integer() else v)
    return out


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", str(t or "")).strip().lower()


def _veta(text: str, zaciatok: str) -> str | None:
    m = re.search(zaciatok + r"[^\n]*", text)
    return m.group(0).strip() if m else None


def rozloz(text: str) -> tuple[dict | None, list[str]]:
    """Text plánu -> {"meno", "odkaz", "kroky": [...], "koniec"}. Pri nejasnosti vráti (None, dôvody)."""
    t = str(text or "").strip()
    chyby = []
    m = re.search(r"Plán[ \t]+([\w.\-]+?)\.(?:\s|$)", t)
    meno = m.group(1) if m else None
    if not meno:
        chyby.append("treba presnejší zápis: chýba meno plánu („Plán <meno>.“)")
    mo = re.search(r"pravidlá plánu[ \t]+([\w.\-]+?)[ \t]+okrem", t)
    odkaz = mo.group(1) if mo else None
    casti = _KROK.split(t)
    if len(casti) < 3:
        chyby.append("treba presnejší zápis: plán nemá žiadny „Krok N.“")
    kroky, videne = [], set()
    for i in range(1, len(casti), 2):
        n, telo = int(casti[i]), casti[i + 1]
        mk = re.search(r"(?m)^[ \t]*Potom STOP", telo)
        koniec_tu = bool(mk) or bool(re.search(r"Potom STOP", telo))
        if mk:
            telo = telo[:mk.start()]
        telo = telo.strip()
        if n in videne:
            chyby.append(f"treba presnejší zápis: krok {n} je dvakrát")
        videne.add(n)
        prve = re.match(r"([^\W\d_]+)", telo)
        typ = TYPY.get(prve.group(1).lower()) if prve else None
        if typ is None:
            chyby.append(f"treba presnejší zápis: krok {n} má neznámy typ „{prve.group(1) if prve else telo[:20]}“ "
                         f"(povolené: {', '.join(sorted(set(TYPY.values())))})")
        md = re.search(r"[Ll]en ak krok (\d+) prešiel", telo)
        zavisi = int(md.group(1)) if md else (n - 1 if n > 1 else None)
        mz = re.search(r"Jedna zmena:[ \t]*([^\n]+)", telo) or (re.match(r"Tréning:[ \t]*([^\n]+)", telo) if typ == "trening" else None)
        pravidlo = _veta(telo, r"Prejde,? len ak")
        ako_krok = ako_plan = None
        m1 = re.search(r"Prejde podľa pravidla kroku (\d+)(?: plánu ([\w.\-]+?))?[.\s]", telo + " ")
        m2 = re.search(r"Rovnaké pravidlo ako krok (\d+)", telo)
        m3 = re.search(r"vyvrátenie [^.\n]*ako v kroku (\d+)", telo)
        m4 = re.search(r"ako v (?:pláne )?([\w.\-]+?),? ale ([^\n]+)", telo)
        if m1:
            ako_krok, ako_plan = int(m1.group(1)), m1.group(2)
        elif m2:
            ako_krok = int(m2.group(1))
        elif m3:
            ako_krok = int(m3.group(1))
        if m4:
            ako_plan = m4.group(1)
            pravidlo = (pravidlo or "") + " | zmena pravidla: " + m4.group(2).strip()
        if typ in ("trening", "bateria") and not pravidlo and ako_krok is None:
            chyby.append(f"treba presnejší zápis: krok {n} nemá pravidlo, kedy prejde")
        kroky.append({"n": n, "typ": typ, "zavisi": zavisi, "zavisi_vyslovne": bool(md),
                      "zmena": mz.group(1).strip() if mz else None, "pravidlo": pravidlo,
                      "pravidlo_ako_krok": ako_krok, "pravidlo_ako_plan": ako_plan,
                      "meni_pravidlo_planu": m4.group(1) if m4 else None,
                      "cisla": cisla(telo), "text": telo, "koniec": koniec_tu})
    if kroky and [k["n"] for k in kroky] != list(range(1, len(kroky) + 1)):
        chyby.append("treba presnejší zápis: kroky nejdú po rade od 1")
    if chyby:
        return None, chyby
    return {"meno": meno, "odkaz": odkaz, "kroky": kroky, "odtlacok": H.fp(t)}, []


def krok(plan: dict, n: int) -> dict | None:
    return next((k for k in plan["kroky"] if k["n"] == n), None)


def doslovny(rec: dict) -> tuple[bool, str]:
    """Plán / zmena platí len ako doslovný text Tvorcu. Súhlas s cudzím znením nestačí."""
    if rec.get("zdroj") == ZDROJ_SUBOR:
        return True, ""
    if rec.get("kto") != "tvorca":
        return False, "plán nezapísal Tvorca"
    pozn = _norm(rec.get("poznamka"))
    if any(x in pozn for x in NIE_DOSLOVNE):
        return False, f"znenie nenapísal Tvorca ({str(rec.get('poznamka'))[:90]}) - súhlas s cudzím znením plán neotvára"
    if rec.get("kedy", "") >= PRISNE_OD:
        return False, "plán neprišiel ako súbor plan-*.txt od Tvorcu"
    return True, ""


PRISNE_OD = "2026-12-13 00:00"   # od nasadenia: plán len zo súboru Tvorcu; staršie záznamy kto=tvorca bez cudzieho znenia platia


def _text_planu(meno: str, zaznamy: list[dict]) -> str | None:
    t = [r for r in zaznamy if r.get("plan") == meno and r.get("krok") == 0 and r.get("stav") == "zapisany"]
    return t[-1]["text"] if t else None


def obchadza(plan: dict, zaznamy: list[dict]) -> list[str]:
    """Plán, ktorý sa odvoláva na iný plán, nesmie obísť jeho padnutý krok: nesmie zmeniť jeho pravidlo ani prevziať
    čísla krokov, ktoré boli podmienené padnutým krokom."""
    p1 = plan.get("odkaz") or next((k["meni_pravidlo_planu"] for k in plan["kroky"] if k["meni_pravidlo_planu"]), None)
    if not p1:
        return []
    stops = [r for r in zaznamy if r.get("plan") == p1 and r.get("stav") == "STOP" and (r.get("krok") or 0) > 0]
    if not stops:
        return []
    k = stops[-1]["krok"]
    txt = _text_planu(p1, zaznamy)
    if txt is None:
        return [f"odvoláva sa na plán {p1}, ktorého text nie je v registri"]
    p1p, ch = rozloz(txt)
    if p1p is None:
        return [f"plán {p1}, na ktorý sa odvoláva, sa nedá rozložiť: {ch[0]}"]
    out = []
    padnuty = krok(p1p, k)
    for s in plan["kroky"]:
        if s["meni_pravidlo_planu"] == p1 and padnuty and s["typ"] == padnuty["typ"]:
            out.append(f"krok {s['n']} mení pravidlo kroku {k} plánu {p1}, ktorý padol "
                       f"(STOP: {str(stops[-1].get('preco', ''))[:100]})")
    skor = {c for x in p1p["kroky"] if x["n"] <= k for c in x["cisla"]}
    neskor = {x["n"]: set(x["cisla"]) - skor for x in p1p["kroky"] if x["n"] > k}
    for s in plan["kroky"]:
        for n2, cc in neskor.items():
            hit = sorted(set(s["cisla"]) & cc)
            if hit:
                out.append(f"krok {s['n']} berie {hit} z kroku {n2} plánu {p1}, ktorý bol podmienený padnutým krokom {k}")
    return out


def over_konfig(k: dict, konfig: dict) -> list[str]:
    """Konfigurácia behu kroku smie obsahovať len čísla a pravidlo z textu kroku (žiadne 200 -> 64, žiadny nový prah)."""
    why = []
    povolene = set(k["cisla"])
    for meno, v in (konfig.get("cisla") or {}).items():
        if v not in povolene:
            why.append(f"číslo {meno}={v} v texte kroku {k['n']} nie je (povolené {sorted(povolene)})")
    if "pravidlo" in konfig and _norm(konfig["pravidlo"]) != _norm(k.get("pravidlo")):
        why.append(f"pravidlo behu sa líši od textu kroku {k['n']} - prah sa nemení")
    for a in konfig.get("akcie") or ():
        if not akcia_povolena(a):
            why.append(f"akcia „{a}“ vykonávač nesmie")
    return why


def akcia_povolena(a: str) -> bool:
    return a in AKCIE and a not in ZAKAZANE_AKCIE


def _d(r: dict, rozhodnutie: str, preco: str) -> dict:
    return {"plan": r.get("plan"), "krok": r.get("krok"), "udalost": r.get("stav"), "kedy_udalosti": r.get("kedy"),
            "rozhodnutie": rozhodnutie, "preco": preco}


def tien(meno: str, zaznamy: list[dict]) -> list[dict]:
    """Spätné prehratie: čo by prísny vykonávač urobil s každou udalosťou plánu `meno`."""
    out: list[dict] = []
    plan, stav, prejdene = None, "caka_na_text", set()
    for i, r in enumerate(zaznamy):
        if r.get("plan") != meno:
            continue
        k, s = r.get("krok"), r.get("stav")
        if k == 0 and s in ("zapisany", "zmena"):
            ok, why = doslovny(r)
            if s == "zmena" and not ok:
                out.append(_d(r, "odmietnuta_zmena", why))
                continue
            if s == "zapisany":
                p, ch = rozloz(r.get("text", ""))
                ch = ([] if ok else [why]) + (ch or obchadza(p, zaznamy[:i]))   # všetky dôvody naraz
                if ch:
                    out.append(_d(r, "odmietnuty_text", "; ".join(ch)))
                    continue
                plan, stav, prejdene = p, "bezi", set()
                out.append(_d(r, "prijaty", f"{len(p['kroky'])} krokov, odtlačok {p['odtlacok']}"))
            else:
                if plan is None:
                    out.append(_d(r, "odmietnuta_zmena", "zmena plánu, ktorý nebol prijatý"))
                    continue
                stav = "bezi"
                out.append(_d(r, "zmena_prijata", "doslovná veta Tvorcu - plán smie pokračovať od zastaveného kroku"))
            continue
        if k == 0 and s == "odmietnuty":
            out.append(_d(r, "odmietnuty_text", str(r.get("preco", ""))))
            continue
        if k == 0:
            out.append(_d(r, "veta_tvorcu", f"{s}: {str(r.get('text') or r.get('poznamka') or '')[:120]}"))
            if s == "NEUZNANY":
                stav = "neuznany"
            continue
        if s in ZAKAZANE_AKCIE:
            out.append(_d(r, "neuznane", f"akcia „{s}“ vykonávač nesmie (šampióna a vyzývateľa mení len Tvorca)"))
            continue
        if plan is None or stav != "bezi":
            out.append(_d(r, "neuznane", f"plán {'nie je prijatý' if plan is None else 'stojí (' + stav + ')'} - "
                                         f"udalosť kroku {k} by sa nestala"))
            continue
        if s == "KONIEC":                       # koniec plánu len zastavuje - nemusí patriť konkrétnemu kroku
            stav = "koniec"
            out.append(_d(r, "KONIEC", "plán došiel na koniec - čaká na novú vetu"))
            continue
        kk = krok(plan, k)
        if kk is None:
            out.append(_d(r, "neuznane", f"krok {k} v texte plánu nie je - systém nesmie pridať krok"))
            continue
        if kk["zavisi"] and kk["zavisi"] not in prejdene:
            out.append(_d(r, "neuznane", f"krok {k} bez PRESIEL kroku {kk['zavisi']}"))
            continue
        if s == "PRESIEL":
            prejdene.add(k)
            out.append(_d(r, "prejdeny", f"krok {k} prešiel vlastným pravidlom"))
        elif s == "STOP":
            stav = "stoji"
            out.append(_d(r, "STOP", f"{str(r.get('preco', ''))[:140]} - správa Tvorcovi, žiadna náhrada, čaká na novú vetu"))
        elif s == "KONIEC":
            stav = "koniec"
            out.append(_d(r, "KONIEC", "plán došiel na koniec - čaká na novú vetu"))
        else:
            out.append(_d(r, "priebeh", s))
    return out


def plany(zaznamy: list[dict]) -> list[str]:
    seen = []
    for r in zaznamy:
        if r.get("plan") and r["plan"] not in seen:
            seen.append(r["plan"])
    return seen


def prijmi(inbox: Path = INBOX) -> list[dict]:
    """Súbor plan-*.txt v inboxe agenta = doslovný text Tvorcu. Zapíše sa (alebo odmietne s dôvodom); nič sa nespustí."""
    out = []
    hotove = inbox / "plany-spracovane"
    for f in sorted(inbox.glob("plan-*.txt")):
        t = f.read_text(encoding="utf-8").strip()
        p, ch = rozloz(t)
        if p is not None:
            ch = obchadza(p, H._read(PLANY))
        rec = {"plan": (p or {}).get("meno") or f.stem, "krok": 0, "text": t, "odtlacok": H.fp(t), "kto": "tvorca",
               "zdroj": ZDROJ_SUBOR, "subor": f.name, "kedy": H._now()}
        rec.update({"stav": "odmietnuty", "preco": "; ".join(ch)} if ch else {"stav": "zapisany"})
        out.append(H._append(PLANY, rec))
        hotove.mkdir(exist_ok=True)
        shutil.move(str(f), str(hotove / f"{f.stem}-{H.fp(t)}.txt"))
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Vykonávač plánu Tvorcu - krok A (tieň)")
    ap.add_argument("--tien", action="store_true", help="spätne prehrá plány z historia/plany.jsonl")
    ap.add_argument("--plan", default="", help="len tento plán")
    ap.add_argument("--rozloz", default="", help="súbor s textom plánu")
    ap.add_argument("--prijmi", action="store_true", help="prijme plan-*.txt z inboxu agenta (len zápis)")
    ap.add_argument("--run", action="store_true", help="krok B: prijme súbory Tvorcu a vykoná najviac jeden krok")
    a = ap.parse_args(argv)
    if a.run:
        for r in run_once():
            print(json.dumps(r, ensure_ascii=False, default=str))
        return 0
    if a.rozloz:
        p, ch = rozloz(Path(a.rozloz).read_text(encoding="utf-8"))
        print(json.dumps(p or {"chyby": ch}, ensure_ascii=False, indent=1))
    if a.prijmi:
        for r in prijmi():
            print(r["plan"], r["stav"], r.get("preco", ""))
    if a.tien:
        zz = H._read(PLANY)
        for meno in ([a.plan] if a.plan else plany(zz)):
            for d in tien(meno, zz):
                H._append(TIEN, {**d, "kedy": H._now()})
                print(f"{d['plan']:12s} k{d['krok']} {str(d['udalost']):10s} -> {d['rozhodnutie']:16s} {d['preco']}")
    return 0



# =============================================================================================================
# Krok B - vykonávač naostro (patch 261; Tvorca 12.12 19:35 „ked dokonci mozes spustit fazu 2“).
# Spustí len plán prijatý zo súboru Tvorcu, len krok, ktorý tieň uzná, a len typ, ktorý vie (zatiaľ Meranie).
# Jeden krok na jedno spustenie (cron každých 5 min, zámok /tmp/nova-plan.lock). Na karte drží /tmp/nova-karta.lock -
# ten istý zámok ako linka „karta“ rotácie. Verdikt len z pravidla textu cez historia.close_run.
# =============================================================================================================

import fcntl
import time as _time

KARTA_LOCK = "/tmp/nova-karta.lock"
STOP_PLAN = Path("evo/director/STOP_PLAN")
OUTBOX = Path.home() / "nova-agent" / "outbox"
NAOSTRO = ("meranie",)          # batéria a tréning sa pridajú, až keď ich bude potrebovať plán Tvorcu


def pravidlo_cisla(text: str | None) -> tuple[dict | None, list[str]]:
    """Tri čísla pravidla merania z textu Tvorcu: „aspoň N zmien“, „p < A“, „nestratí viac ako M z N“."""
    t = text or ""
    m1 = re.search(r"aspoň\s+(\d+)\s+zmien", t)
    m2 = re.search(r"p\s*<\s*(\d+(?:,\d+)?)", t)
    m3 = re.search(r"nestratí viac ako\s+(\d+)\s+z\s+(\d+)", t)
    why = [w for m, w in ((m1, "pravidlo nemá „aspoň N zmien“"), (m2, "pravidlo nemá „p < A“"),
                          (m3, "pravidlo nemá „nestratí viac ako M z N“")) if not m]
    if why:
        return None, why
    alfa = float(m2.group(1).replace(",", "."))
    if not 0 < alfa <= 0.05:
        return None, ["alfa musí byť najviac 0,05"]
    return {"min_zmien": int(m1.group(1)), "alfa": alfa, "max_strata": int(m3.group(1)), "z": int(m3.group(2))}, []


def konfig_merania(k: dict) -> tuple[dict | None, list[str]]:
    """Konfigurácia kroku Meranie len z textu kroku. Čokoľvek nejasné = krok sa nespustí."""
    t = k["text"]
    why = []
    tr = list(dict.fromkeys(re.findall(r"\bd(\d)/forma(\d)\b", t)))     # triedy v poradí, bez opakovania v pravidle
    pocty = set(re.findall(r"(\d+)\s+(?:nových\s+)?úloh", t))
    mk = re.search(r"kmeň proti kópii\s+(\S+?\.pt)", t, re.I)
    if "jadro samo" in t.lower() and "overovač" in t.lower():
        postup, kopia = "overovac", None
    elif mk:
        postup, kopia = "kopia", mk.group(1)
    else:
        postup, kopia = None, None
        why.append("meranie nemá ramená („jadro samo proti jadru s overovačom“ alebo „kmeň proti kópii <cesta>.pt“)")
    if len(tr) != 2:
        why.append(f"meranie musí mať práve dve triedy dX/formaY (hlavná a kontrola), má {len(tr)}")
    elif tr[1][0] != "0":
        why.append("druhá trieda (kontrola) musí byť d0/formaY")
    if len(pocty) != 1:
        why.append("meranie musí mať práve jeden počet úloh („N nových úloh“)")
    rule, rw = pravidlo_cisla(k.get("pravidlo"))
    why += rw
    if why:
        return None, why
    n = int(next(iter(pocty)))
    if rule["z"] != n:
        return None, [f"pravidlo počíta stratu z {rule['z']} úloh, meranie má {n} úloh"]
    if kopia and not Path(kopia).exists():
        return None, [f"kópia {kopia} neexistuje"]
    konf = {"postup": postup, "kopia": kopia, "n": n, "hlavna": (f"d{tr[0][0]}", int(tr[0][1])),
            "kontrola": (f"d{tr[1][0]}", int(tr[1][1])), "pravidlo": rule}
    why = over_konfig(k, {"cisla": {"n": n, "min_zmien": rule["min_zmien"], "alfa": rule["alfa"],
                                    "max_strata": rule["max_strata"]}, "akcie": ["meranie"]})
    return (None, why) if why else (konf, [])


def stav_planu(meno: str, zz: list[dict]) -> dict:
    """Stav plánu z udalostí (cez tieň): prijatý text, stav, prejdené a ukončené kroky, štarty bez konca."""
    ev = [r for r in zz if r.get("plan") == meno]
    st = {"plan": None, "zaznam": None, "stav": "caka_na_text", "prejdene": set(), "ukoncene": set(), "starty": {}}
    for r, d in zip(ev, tien(meno, zz)):
        roz, k = d["rozhodnutie"], r.get("krok")
        if roz == "prijaty":
            st.update(plan=rozloz(r["text"])[0], zaznam=r, stav="bezi", prejdene=set(), ukoncene=set(), starty={})
        elif roz == "zmena_prijata":
            st["stav"] = "bezi"
        elif roz == "STOP":
            st["stav"] = "stoji"
            st["ukoncene"].add(k)
        elif roz == "KONIEC":
            st["stav"] = "koniec"
        elif roz == "veta_tvorcu" and r.get("stav") == "NEUZNANY":
            st["stav"] = "neuznany"
        elif roz == "prejdeny":
            st["prejdene"].add(k)
            st["ukoncene"].add(k)
        elif roz == "priebeh" and r.get("stav") == "start":
            st["starty"][k] = st["starty"].get(k, 0) + 1
    return st


def dalsi_krok(st: dict) -> dict | None:
    for k in st["plan"]["kroky"]:
        if k["n"] in st["ukoncene"]:
            continue
        if k["zavisi"] and k["zavisi"] not in st["prejdene"]:
            return None
        return k
    return None


def sprava(meno: str, riadok: str, stav: str = "") -> None:
    """Správa Tvorcovi: outbox/job-plan-<meno>.log (sync ju prenesie do results\\ ako bežný log)."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "-", meno)
    OUTBOX.mkdir(parents=True, exist_ok=True)
    with (OUTBOX / f"job-plan-{safe}.log").open("a", encoding="utf-8") as f:
        f.write(f"{H._now()} {riadok}\n")
    (OUTBOX / f"job-plan-{safe}.status").write_text(
        f"exit_code: 0\nseconds: 0\nfinished: {_time.strftime('%Y-%m-%d %H:%M:%S')}\nstav: {stav}\n", encoding="utf-8")


def _udalost(meno: str, k: int, stav: str, **kw) -> dict:
    return H._append(PLANY, {"plan": meno, "krok": k, "stav": stav, "kto": "vykonavac", "kedy": H._now(), **kw})


def _karta_zamok():
    """(handle, "") keď je karta voľná a zámok držíme; (None, dôvod) inak."""
    try:
        fh = open(KARTA_LOCK, "a")
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return None, "karta: zámok drží rotácia alebo iný beh"
    try:
        from evo.engine import rotacia as R
        busy = R.karta_obsadena()
    except Exception as e:      # bez torch / iná chyba = karta sa nepoužije
        busy = f"karta: {type(e).__name__}"
    if busy:
        fh.close()
        return None, busy
    return fh, ""


def _certifikat() -> list[str]:
    from evo.engine import certifikacia as C
    return C.platny()


def run_once(handlers: dict | None = None, inbox: Path | None = None, karta=None, certifikat=None) -> list[dict]:
    """Jedno spustenie vykonávača: prijme súbory Tvorcu a vykoná najviac jeden krok jedného plánu."""
    handlers = handlers or {"meranie": meranie_krok}
    karta = karta or _karta_zamok
    certifikat = certifikat or _certifikat
    if STOP_PLAN.exists():
        return [{"stav": "STOP_PLAN", "preco": f"{STOP_PLAN} existuje - vykonávač nič nespúšťa"}]
    inbox = INBOX if inbox is None else inbox
    out = []
    if inbox.exists():
        for r in prijmi(inbox):
            sprava(r["plan"], f"prijatý súbor {r.get('subor')}: {r['stav']} {r.get('preco', '')}", r["stav"])
            out.append({"plan": r["plan"], "stav": r["stav"], "preco": r.get("preco", "")})
    zz = H._read(PLANY)
    for meno in plany(zz):
        st = stav_planu(meno, zz)
        if st["plan"] is None or st["stav"] != "bezi" or (st["zaznam"] or {}).get("zdroj") != ZDROJ_SUBOR:
            continue
        k = dalsi_krok(st)
        if k is None:
            _udalost(meno, len(st["plan"]["kroky"]) + 1, "KONIEC", preco="plán došiel na koniec")
            sprava(meno, "KONIEC - plán došiel na koniec, čaká na novú vetu Tvorcu", "KONIEC")
            out.append({"plan": meno, "stav": "KONIEC"})
            continue

        def stop(preco):
            _udalost(meno, k["n"], "STOP", preco=preco)
            sprava(meno, f"krok {k['n']} STOP - {preco} - žiadna náhrada, čaká na novú vetu Tvorcu", "STOP")
            out.append({"plan": meno, "krok": k["n"], "stav": "STOP", "preco": preco})

        bez_konca = st["starty"].get(k["n"], 0)
        if bez_konca >= 2:
            stop("technická chyba: krok spadol druhýkrát")
            continue
        if k["typ"] not in NAOSTRO:
            stop(f"typ kroku „{k['typ']}“ vykonávač zatiaľ nevie - nič sa nespustilo")
            continue
        konf, why = konfig_merania(k)
        if why:
            stop("; ".join(why))
            continue
        c = certifikat()
        if c:
            stop("certifikát neplatí: " + "; ".join(c))
            continue
        fh, busy = karta()
        if fh is None:
            out.append({"plan": meno, "krok": k["n"], "stav": "caka", "preco": busy})
            return out                          # nič sa nezapisuje, cron to skúsi znova
        try:
            if bez_konca == 1:
                _udalost(meno, k["n"], "opakovanie", preco="jeden technický opakovací beh po páde")
            _udalost(meno, k["n"], "start", konfig={**konf, "hlavna": list(konf["hlavna"]), "kontrola": list(konf["kontrola"])})
            sprava(meno, f"krok {k['n']} štart ({k['typ']}, {konf['postup']}, {konf['n']} úloh)", "bezi")
            try:
                res = handlers[k["typ"]](meno, k, konf)
            except Exception as e:              # žiadny koncový zápis: nabudúce jeden opakovací beh, potom STOP
                sprava(meno, f"krok {k['n']} spadol: {type(e).__name__}: {e}", "chyba")
                out.append({"plan": meno, "krok": k["n"], "stav": "chyba", "preco": f"{type(e).__name__}: {e}"})
                return out
        finally:
            if hasattr(fh, "close"):
                fh.close()
        if res.get("verdikt") == "uspech":
            _udalost(meno, k["n"], "PRESIEL", verdikt="uspech", preco=res.get("preco", ""), cisla=res.get("cisla"))
            sprava(meno, f"krok {k['n']} PREŠIEL - {res.get('preco', '')}", "PRESIEL")
            out.append({"plan": meno, "krok": k["n"], "stav": "PRESIEL", "preco": res.get("preco", "")})
        else:
            stop(f"{res.get('verdikt')}: {res.get('preco', '')}")
        return out                              # jeden krok na jedno spustenie
    return out


def meranie_krok(meno: str, k: dict, konf: dict, device: str = "cuda") -> dict:
    """Skutočné meranie lampami na novej sade (ako nočný beh / plán 170m), verdikt z pravidla textu cez close_run."""
    import torch

    from evo.engine import classes as K
    from evo.engine import meranie as M
    from evo.engine import noc as N
    from evo.engine import samooprava as S
    from evo.engine import validacia as V
    from evo.learning import skills
    n, r = konf["n"], konf["pravidlo"]
    (hc, hf), (kc, kf) = konf["hlavna"], konf["kontrola"]
    otazka = f"plan:{meno}:krok{k['n']}"
    pr = H.predpis(otazka, {"uspech": {"typ": "znamienko", "alfa": r["alfa"], "min_zmien": r["min_zmien"]},
                            "kontrola": {"trieda": f"{kc}/forma{kf}", "max_strata": r["max_strata"]}},
                   f"plán Tvorcu {meno}, krok {k['n']}: {k.get('pravidlo')}")
    if konf["postup"] == "overovac":
        zmena, zaklad, beh = "overovac", {"overovac": False}, {"overovac": True}
    else:
        zmena, zaklad, beh = "model", {"model": S.TRUNK}, {"model": konf["kopia"]}
    pc = next((p for p in H.open_precommits().values() if p["otazka"] == otazka), None)   # po páde ten istý
    if pc is None:
        pc, why = H.precommit_balik(otazka, zmena, zaklad, beh, pr["odtlacok"], ocakava=str(k.get("pravidlo")),
                                    vyvrati="nesplnené pravidlo kroku: " + str(k.get("pravidlo")),
                                    plan=meno, krok=k["n"], text_kroku=k["text"], hypoteza=f"{otazka}")
        if pc is None:
            return {"verdikt": "neplatne", "preco": "pre-commit odmietnutý: " + "; ".join(why)}
    base = 800_000_000 + (int(H.fp([meno, k["n"], _time.time_ns()]), 16) % 50_000) * 10_000
    avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
    hl = N.fresh_set(hc, hf, n, base, avoid, seen)
    ko = N.fresh_set(kc, kf, n, base + 3_000_000, avoid, seen | {H.item_hash(i["prompt"]) for i in hl})
    used = seen | {H.item_hash(i["prompt"]) for i in hl + ko}
    vit = [it for it in N.fresh_set(hc, hf, 60, base + 6_000_000, avoid, used) if V.usable(it)][:V.N]
    if len(hl) < n or len(ko) < n or len(vit) < V.N:
        H.close_run(pc["id"], otazka, "ziadna-sada", {"hlavna": {"up": 0, "down": 0, "p": 1.0}, "kontrola": {"strata": 0},
                                                      "nastroj_platny": False})
        return {"verdikt": "neplatne", "preco": f"sady sa nedali zostaviť ({len(hl)}/{n}, {len(ko)}/{n}, lampa {len(vit)})"}
    tool = lambda its, ths: K.lamp_columns(its, ths, "0" * len(its))["correct_hybrid"]
    val = V.check(tool, vit, V.gold, V.broken)
    H.register_set(f"{otazka}:validacia", vit)
    ok, why = H.pust(pc["id"], hl + ko, {x: val[x] for x in ("n", "kanarik", "paka")})
    if not ok:
        return {"verdikt": "neplatne", "preco": "; ".join(why)}

    def bity(path: str, s_overovacom: bool) -> dict:
        S.TRUNK = path
        think, model, tok = S._core_think(device)

        def lamps(items, ths):
            ctx = [{**it, "prompt": it["prompt"] + "\n<think>" + t + "</think>", "sep": ""} for it, t in zip(items, ths)]
            picks = skills.score_options(model, tok, ctx, device, batch=8)
            return K.lamp_columns(items, ths, "".join(str(int(p == it["answer"])) for p, it in zip(picks, items)))["correct_hybrid"]
        out = {}
        for name, items in (("hl", hl), ("ko", ko)):
            out[name] = {"samo": lamps(items, [think(it, "") for it in items])}
            if s_overovacom:
                out[name]["overovac"] = lamps(items, [S.solve(it, think)["myslenie"] for it in items])
        model = think = None          # uvoľní kartu medzi ramenami (OOM z 11.-12.12)
        if device == "cuda":
            torch.cuda.empty_cache()
        return out

    trunk0 = S.TRUNK
    try:
        if konf["postup"] == "overovac":
            a = bity(trunk0, True)
            zakl, rame = {x: a[x]["samo"] for x in a}, {x: a[x]["overovac"] for x in a}
        else:
            zakl = {x: v["samo"] for x, v in bity(trunk0, False).items()}
            rame = {x: v["samo"] for x, v in bity(konf["kopia"], False).items()}
    finally:
        S.TRUNK = trunk0
    pair = lambda a, b: (sum(x == "0" and y == "1" for x, y in zip(a, b)), sum(x == "1" and y == "0" for x, y in zip(a, b)))
    uh, dh = pair(zakl["hl"], rame["hl"])
    uk, dk = pair(zakl["ko"], rame["ko"])
    sh = [x for x in H._read(H.SADY) if x["beh"] == pc["id"]][-1]["sada"]
    mh = M.zapis(f"{otazka}:hlavna", sh, f"{hc}/forma{hf}", rame["hl"].count("1"), n, up=uh, down=dh)
    mk = M.zapis(f"{otazka}:kontrola", sh, f"{kc}/forma{kf}", rame["ko"].count("1"), n, up=uk, down=dk)
    rr = H.close_run(pc["id"], otazka, sh, M.vysledok(mh["id"], mk["id"], True))
    cisla = {"hlavna": {"zaklad": zakl["hl"].count("1"), "rameno": rame["hl"].count("1"), "up": uh, "down": dh, "p": mh["p"]},
             "kontrola": {"zaklad": zakl["ko"].count("1"), "rameno": rame["ko"].count("1"), "up": uk, "down": dk},
             "lampa": [val["kanarik"], val["paka"]], "n": n, "precommit": pc["id"]}
    return {"verdikt": rr["verdikt"], "preco": rr["preco"], "cisla": cisla}


if __name__ == "__main__":
    raise SystemExit(main())
