"""Cyklus obnovy jadra (patch 262).

Tvorca 12.12.2026: 21:09 „Chcem jadro, čo sa samo obnovuje a vylepšuje. Prejdeme na pôvodnú myšlienku.“,
21:14 „Otvaram trening 170m pre ciklus onovy“, 21:18 „Suhlasim“ (pravidlá: predpis obnova:pravidla).

Jedno kolo = diagnostika základu -> slabina -> prvá nevyvrátená hypotéza z katalógu -> materiál z jadra (vlastné
overené reťaze + vlastné správne odpovede na schopnosti batérie) -> pre-commit, nové sady, lampa -> tréning kópie ->
meranie (kópia proti základu) + batéria -> verdikt podľa zapečatených pravidiel -> prijatie (nový základ) alebo
zápis vyvrátenia -> ďalšie kolo. Kmeň ani šampión sa neprepisujú. Vyčerpaný katalóg = STOP a správa Tvorcovi.

    python -m evo.engine.obnova --kolo      # jedno kolo (cron, zámok /tmp/nova-obnova.lock + zámok karty)
    python -m evo.engine.obnova --stav
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from evo.engine import historia as H

DIR = Path("evo/director/obnova")
STOP = Path("evo/director/STOP_OBNOVA")
KMEN = "evo/director/kept/NOVA8-170M-koniec-1415000.pt"
KMEN_RETAZE = "data/recipes/self_chains_170m_accepted"
RECIPES = Path("data/recipes")
CHALLENGERS = Path("evo/director/challengers")
PRAVIDLA, UCENIE = "obnova:pravidla", "obnova:ucenie"
TRIEDY = (("d1", 1), ("d1", 0))           # slabiny, ktoré cyklus smie cieliť (d2/forma1 a hĺbka 3 sú zavreté)
# Patch 272 (Tvorca 13.12 19:31 „pokial sa jadro prepracuje mozeme otvorit hlbku 2“ + voľba „Obe d1 triedy ≥ 90 %“):
TRIEDY_D2 = (("d2", 1), ("d2", 0))
HLBKA2, OTAZKA_HLBKA2 = "obnova:hlbka2", "obnova:hlbka-2"
# Patch 287 (Tvorca 21.12 09:19 voľba „Hĺbka 3 do cyklu“ - „Pridať ju ako triedu s rovnakým sudcom a pravidlami a odmenu
# H8 na nej spustiť ako prvú.“): triedy hĺbky 3, stráž hĺbky 2 (ako stráž hĺbky 1 pri hĺbke 2), vlastné reťaze hĺbky 3.
TRIEDY_D3 = (("d3", 1), ("d3", 0))
HLBKA3, OTAZKA_HLBKA3 = "obnova:hlbka3", "obnova:hlbka-3"
N_DIAG, N_MER, N_OPAK = 150, 300, 300
KATALOG = (
    {"id": "H1-opakovanie", "zmena": "material", "steps": 12000, "lr": 1e-4, "rank": 16,
     "popis": "vlastné overené reťaze + vlastné správne odpovede na všetky schopnosti batérie"},
    {"id": "H2-lr", "zmena": "recept", "steps": 12000, "lr": 5e-5, "rank": 16, "popis": "ako H1, lr 5e-5"},
    {"id": "H3-kroky", "zmena": "recept", "steps": 6000, "lr": 1e-4, "rank": 16, "popis": "ako H1, 6 000 krokov"},
    {"id": "H4-hodnost", "zmena": "recept", "steps": 12000, "lr": 1e-4, "rank": 8, "popis": "ako H1, hodnosť 8"},
    # Patch 266 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“): cielené opakovanie chýb. Jediná zmena oproti H2
    # (jediná prijatá hypotéza) je pridaný materiál: úlohy slabej triedy, ktoré základ sám pokazil a ktorým overovač
    # opravil začiatok tak, že riešenie sedí. Pôvod: pomoc overovača sa eviduje oddelene (source obnova-chyby-overovac).
    {"id": "H5-chyby", "zmena": "material", "steps": 12000, "lr": 5e-5, "rank": 16, "chyby": True,
     "popis": "ako H2 + vlastné chyby slabej triedy s riešením, ktorému overovač opravil začiatok"},
    # Patch 268 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“, bod 4 poslania): cielené vyhľadávanie podľa slabiny.
    # Diagnostika vzoru chýb (ktoré vlastnosti úloh základ kazí častejšie), potom hľadanie nových úloh s týmto vzorom
    # v generátore úloh a reťaz zo štruktúry úlohy (skladač mimo jadra, overená tým istým overovačom). Jediná zmena
    # oproti H2: pridaný materiál. Pôvod a licencia sa evidujú pri materiáli.
    {"id": "H6-vzor", "zmena": "material", "steps": 12000, "lr": 5e-5, "rank": 16, "vzor": True,
     "popis": "ako H2 + nové úlohy so vzorom, ktorý základ najčastejšie kazí, s reťazou zo štruktúry (overenou)"},
)
N_VZOR_DIAG, N_VZOR, VZOR_MIN_N = 600, 2000, 40
ZDROJ_VZORU = {"zdroj": "generátor úloh projektu (evo.learning.skills.item, conflict)", "licencia": "vlastný kód projektu",
               "riesenie": "skladač reťaze zo štruktúry úlohy mimo jadra, prijaté len ak ju overovač (samooprava.fits) uzná"}
N_CHYBY, CHYBY_MIN = 2000, 150
# Patch 281 (Tvorca 17.12 07:52 „Navrhujem zasobaren a vyhradit mu pamet aj kartu. Navrhujem 50 hypotez. A tie sa dostanu
# do ucenia. Treba zapojit aj logiku matematiku aprogramovanie.“; voľby „20 logika / 15 mat. / 15 prog.“, „Áno, rovnaké
# pravidlá“, „Hneď po zásobárni, pred ďalšími H1–H4“): triedy matematiky a programovania (evo.engine.oblasti) s rovnakým
# sudcom ako logika a hypotézy učiteľa Qwen4 zo zásobárne. Pomoc učiteľa sa eviduje oddelene (udalosť material_ucitela),
# nikdy sa nevydáva za vlastnú prácu jadra. Hypotézy zo zásobárne platia len so zapečateným odtlačkom (obnova:katalog-qwen4).
OTAZKA_OBLASTI = "obnova:oblasti-mat-prog"
KATALOG_Q4, PORADIE_Q4 = "obnova:katalog-qwen4", "obnova:poradie-qwen4"
BANKA = RECIPES / "qwen4-banka"
UCITEL_Q4 = "Qwen4-35B-A3B (abliterated, SC117 UD-Q3_K_XL)"
# Patch 282 (Tvorca 18.12 22:20 „suhlasim“: 1) hypotézy Qwen4 pre logiku hneď dopredu, 2) matematika a programovanie cez
# rebrík náročnosti): stupne 1-4 (evo.engine.oblasti), skúška stupňa ako pri hĺbke 2 (predpis obnova:rebrik), hypotéza
# H7 = krátke reťaze zo skladača (overené), triedy s otvorenou hypotézou učiteľa prvé (predpis obnova:poradie-qwen4-logika).
REBRIK, UCITEL_PRVY = "obnova:rebrik", "obnova:poradie-qwen4-logika"
H7 = {"id": "H7-skladac", "zmena": "material", "steps": 12000, "lr": 5e-5, "rank": 16, "skladac": True,
      "popis": "ako H2 + úlohy aktuálneho stupňa s krátkou reťazou zo skladača (napr. „7 * 6 = 42“), overenou zo zadania"}
N_SKLADAC = 2000
# Patch 285 (Tvorca 19.12 13:54 „Malo by sa automaticky vsetko tocit ked nema nove hypotezy tak stare a nevyriesene.
# Nechcem aby sa zastavoval. Hlavne logika a programovanie.“): po vyčerpaní katalógu návrat k nevyriešeným hypotézam
# (nové sady, rovnaké pravidlá, potvrdenie na druhej sade), technická chyba kolo preskočí namiesto zastavenia, poradie
# oblastí logika -> programovanie -> matematika. Otázky zavreté Tvorcom sa nevracajú.
NAVRAT, PRIORITA = "obnova:navrat", "obnova:priorita-oblasti"
MAX_NAVRAT = 50
VETA_NAVRAT = "Tvorca 19.12 13:54 „Malo by sa automaticky vsetko tocit ked nema nove hypotezy tak stare a nevyriesene.“"
# Patch 286 (Tvorca 20.12 20:57 „mozno bolo by dobre dat jadru nejake odmenovanie. ked sa mu nieco podari aby mal aj odmenu
# skor si bude vedome svojho posunu.“, 21:00 „sprav to odmenovanie a ked bude krivka na hranici nahody tak podla toho
# dostane hodnotu.“): hypotéza H8 = učenie s odmenou (evo.learning.odmena). Jadro píše vlastné pokusy, to isté meranie ako
# v cykle ich ohodnotí voči náhode (správne z myslenia 1, tip 0, zle -c/(1-c)); s predpisom obnova:odmena ide H8 na triede
# prvá. Zmena oproti doterajším hypotézam je postup učenia (nie materiál ani recept).
ODMENA = "obnova:odmena"
H8 = {"id": "H8-odmena", "zmena": "postup", "steps": 400, "lr": 5e-5, "rank": 16, "odmena": True, "skupina": 8,
      "na_krok": 8, "teplota": 0.8, "kotva": 0.5, "limit_min": 75,
      "popis": "učenie s odmenou: 8 vlastných pokusov jadra na úlohu, odmena z merania voči náhode (správne z myslenia 1, "
               "tip 0, zle -c/(1-c)), učí sa výhoda v skupine; kotva vlastné reťaze + opakovanie + text"}
N_ODMENA = 3600
VETA_ODMENA = ("Tvorca 20.12 21:00 „sprav to odmenovanie a ked bude krivka na hranici nahody tak podla toho dostane "
               "hodnotu.“")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")


def zid(path: str) -> str:
    return "kmen" if path == KMEN else H.fp(path)[:8]


def stav() -> dict:
    f = DIR / "stav.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"zaklad": KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi"}


def uloz(st: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "stav.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


def zapis_kolo(rec: dict) -> dict:
    DIR.mkdir(parents=True, exist_ok=True)
    rec = {**rec, "kedy": _now()}
    with (DIR / "kola.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def kola() -> list[dict]:
    f = DIR / "kola.jsonl"
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] if f.exists() else []


def sprava(riadok: str, stav_: str = "") -> None:
    from evo.engine import plan as P
    P.sprava("obnova", riadok, stav_)


def otazka(zaklad_id: str, hid: str, cls: tuple | None = None) -> str:
    """Otázka hypotézy na základe. Pre najslabšiu triedu základu (slabinu z diagnostiky) tvar obnova:<základ>:<hyp>
    ako pred patchom 267; pre ďalšiu triedu obnova:<základ>:<hyp>:<hĺbka>f<forma>."""
    return f"obnova:{zaklad_id}:{hid}" if cls is None else f"obnova:{zaklad_id}:{hid}:{cls[0]}f{cls[1]}"


def triedy_podla_slabiny(diag: dict) -> list[tuple[str, int]]:
    """Patch 267 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“): triedy od najslabšej; prvá je slabina."""
    out = []
    for k in sorted(diag, key=lambda x: (diag[x]["spravne"] / max(1, diag[x]["n"]), x)):
        c, f = k.split("/forma")
        out.append((c, int(f)))
    return out


def hlbka2_otvorena() -> bool:
    return any(r.get("otazka") == OTAZKA_HLBKA2 and r.get("stav") == "otvorena" for r in H._read(H.ROZ)) and \
        OTAZKA_HLBKA2 not in H.closed()


def hlbka3_otvorena() -> bool:
    """Patch 287: triedy hĺbky 3 sú v cykle len s otvorenou otázkou (veta Tvorcu) a zapečateným predpisom."""
    return bool(H.predpis_aktualny(HLBKA3)) and OTAZKA_HLBKA3 not in H.closed() and \
        any(r.get("otazka") == OTAZKA_HLBKA3 and r.get("stav") == "otvorena" for r in H._read(H.ROZ))


def oblasti_otvorene() -> bool:
    """Patch 281: triedy matematiky a programovania sú v cykle, len keď je otázka otvorená vetou Tvorcu."""
    return any(r.get("otazka") == OTAZKA_OBLASTI and r.get("stav") == "otvorena" for r in H._read(H.ROZ)) and \
        OTAZKA_OBLASTI not in H.closed()


def stupen(oblast: str, st: dict | None = None) -> int:
    """Patch 282: aktuálny stupeň oblasti (1-4). Bez predpisu obnova:rebrik stupeň 4 (úlohy patchu 281)."""
    from evo.engine import oblasti as OB
    if not H.predpis_aktualny(REBRIK):
        return OB.STUPNE
    st = st if st is not None else stav()
    return int((st.get("stupne") or {}).get(oblast, 1))


def triedy_oblasti(st: dict | None = None) -> tuple:
    from evo.engine import oblasti as OB
    out = ()
    for ob in OB.OBLASTI:
        m = OB.meno_triedy(ob, stupen(ob, st))
        out += ((m, 1), (m, 0))
    return out


def aktivne_triedy(st: dict | None = None) -> tuple:
    return (TRIEDY + (TRIEDY_D2 if hlbka2_otvorena() else ()) + (TRIEDY_D3 if hlbka3_otvorena() else ())
            + (triedy_oblasti(st) if oblasti_otvorene() else ()))


def nazov_triedy(cls) -> str:
    from evo.engine import oblasti as OB
    if OB.je_oblast(cls):
        ob, sp = OB.rozlož(cls[0])
        return f"{'matematika' if ob == 'mat' else 'programovanie'} stupeň {sp} forma {cls[1]}"
    return f"hĺbka {cls[0][1:]} forma {cls[1]}"


def diag_aktualna(st: dict) -> bool:
    """Diagnostika patrí k základu; patch 281: po otvorení oblastí musí pokrývať aj ich triedy (inak nová diagnostika)."""
    if not (st.get("diag") and st.get("diag_zaklad") == st["zaklad"]):
        return False
    if hlbka3_otvorena() and not all(f"{c}/forma{f}" in st["diag"] for c, f in TRIEDY_D3):     # patch 287
        return False
    return not oblasti_otvorene() or all(f"{c}/forma{f}" in st["diag"] for c, f in triedy_oblasti(st))


def katalog_q4() -> list[dict]:
    """Patch 281: hypotézy učiteľa Qwen4 zo zásobárne - len ak sa súbor zhoduje so zapečateným odtlačkom a každá má
    neprázdny materiál. Inak žiadne (zmena súboru bez nového predpisu = hypotézy neplatia)."""
    p = H.predpis_aktualny(KATALOG_Q4)
    f = BANKA / "hypotezy.json"
    if not p or not f.exists():
        return []
    hy = json.loads(f.read_text(encoding="utf-8"))
    if H.fp(hy) != p["pravidlo"].get("odtlacok"):
        return []
    out = []
    for h in hy:
        m = Path(h.get("material", ""))
        if h.get("qwen4") and (m / "material.jsonl").exists() and (m / "material.jsonl").stat().st_size > 0:
            out.append(h)
    return out


def katalog() -> list[dict]:
    return (list(KATALOG) + ([H7] if H.predpis_aktualny(REBRIK) else []) + katalog_q4()
            + ([H8] if H.predpis_aktualny(ODMENA) else []))


def hodi_sa(h: dict, cls) -> bool:
    """Patch 281: hypotéza učiteľa len pre svoju oblasť (logika = hĺbka 2); H5/H6 (overovač reťazí protirečenia) len
    pre triedy logiky."""
    from evo.engine import oblasti as OB
    if cls is None:
        return not h.get("qwen4") and not h.get("odmena")
    if h.get("odmena"):                          # patch 286: odmena na každej triede (meranie triedy dá odmenu)
        return True
    if h.get("qwen4"):
        return cls[0] == "d2" if h.get("oblast") == "logika" else cls[0] == h.get("oblast")
    if h.get("chyby") or h.get("vzor"):
        return not OB.je_oblast(cls)
    if h.get("skladac"):
        return OB.je_oblast(cls)
    return True


def _prva_trieda(st: dict):
    """Trieda so starým tvarom otázky na tomto základe: slabina z prvej diagnostiky základu (patch 272 ju uloží, aby
    sa po otvorení hĺbky 2 a novej diagnostike nezmenila). Bez záznamu slabina aktuálnej diagnostiky."""
    lg = st.get("legacy") or {}
    if lg.get("zaklad") == st["zaklad"]:
        return tuple(lg["trieda"])
    if st.get("diag") and st.get("diag_zaklad") == st["zaklad"]:
        return triedy_podla_slabiny(st["diag"])[0]
    return None


def otazka_triedy(st: dict, hid: str, cls: tuple) -> str:
    prva = _prva_trieda(st) == tuple(cls)
    return otazka(st["zaklad_id"], hid) if prva or not st.get("diag") else otazka(st["zaklad_id"], hid, cls)


PORADIE = "obnova:poradie"
SADA = "obnova:sada"


def n_hlavna(st: dict, cls) -> int:
    """Patch 270 (Tvorca 13.12 18:42: „Pri ~90 % je správna oprava väčšia sada, nie mäkší súd.“): počet nových úloh
    hlavnej triedy podľa predpisu obnova:sada pre triedy začaté po ňom; kontrola hĺbky 0 ostáva N_MER (300)."""
    p = po_predpise(st, cls, SADA)
    return int(p["pravidlo"]["hlavna"]) if p else N_MER


def po_predpise(st: dict, cls, meno: str) -> dict | None:
    """Zapečatený predpis `meno` platí pre (základ, triedu) len vtedy, ak na tejto dvojici nezačalo žiadne kolo pred jeho
    zapečatením (Tvorca 13.12 18:42: „Obe zmeny platia až od ďalšej triedy“). Inak None = pôvodné správanie."""
    p = H.predpis_aktualny(meno)
    if not p or cls is None:
        return None
    dvojica = {otazka_triedy(st, h["id"], cls) for h in katalog()}
    if any(r.get("udalost") == "start" and r.get("otazka") in dvojica and str(r.get("kedy", "")) < str(p.get("kedy", ""))
           for r in kola()):
        return None
    return p


PORADIE_D2 = "obnova:poradie-hlbka2"
STRAZ = "obnova:straz-d1"


def znovu_otvorene(q: str) -> str:
    """Patch 280: ak Tvorca otázku znovu otvoril (historia.reopen), jeho veta je nový dôvod pre-commitu - inak by brána
    170M (bod 5) odmietla opakovanie vyvrátenej hypotézy s rovnakým dôvodom."""
    rr = [r for r in H._read(H.ROZ) if r.get("otazka") == q and r.get("stav") == "otvorena" and r.get("kto") == "tvorca"]
    return f" | znovu otvorené Tvorcom {rr[-1].get('kedy', '')}: {rr[-1].get('preco', '')}" if rr else ""


def straz_poklesla(us: int, ds: int) -> tuple[bool, float | None]:
    """Patch 278 (Tvorca 16.12 18:16 „ano mozes“ na možnosť 2): stráž hĺbky 1 ako batéria - kópia je horšia len pri
    významnom poklese (párovo na tých istých úlohách: jednostranný znamienkový test strát proti ziskom, alfa z predpisu
    obnova:straz-d1). Bez predpisu pôvodné pravidlo z obnova:hlbka2 (hrubé straty nad limit) - rozhodne volajúci."""
    from math import comb
    p = H.predpis_aktualny(STRAZ)
    if not p or p["pravidlo"].get("typ") != "vyznamny_pokles":
        return False, None
    n = us + ds
    pv = (sum(comb(n, k) for k in range(ds, n + 1)) / 2 ** n) if n else 1.0
    return pv < float(p["pravidlo"].get("alfa", 0.05)), round(pv, 6)


def _poradie_pred_281(st: dict, cls) -> list[dict]:
    """Patch 269 (Tvorca 13.12 18:42): na novej triede najprv hypotézy, ktoré na doterajších základoch prešli
    (podľa predpisu obnova:poradie), potom ostatné v pôvodnom poradí. Bez predpisu pôvodné poradie katalógu.
    Patch 277 (Tvorca 14.12 14:06 „Ano“ na „Má ísť H6 na hĺbke 2 hneď po H5?“): na triedach hĺbky 2 poradie
    z predpisu obnova:poradie-hlbka2 - platí aj pre triedu hĺbky 2, na ktorej už kolo začalo (otázka sa týkala
    práve bežiacej hĺbky 2); hypotézy, ktoré už prebehli, sú zavreté a neopakujú sa."""
    kat = katalog()
    if cls is not None and cls[0] == "d2":
        p2 = H.predpis_aktualny(PORADIE_D2)
        if p2:
            idx = {hid: i for i, hid in enumerate(p2["pravidlo"]["poradie"])}
            return sorted(kat, key=lambda h: (idx.get(h["id"], len(idx)), kat.index(h)))
    p = po_predpise(st, cls, PORADIE)
    if not p:
        return kat
    idx = {hid: i for i, hid in enumerate(p["pravidlo"]["poradie"])}
    return sorted(kat, key=lambda h: (idx.get(h["id"], len(idx)), kat.index(h)))


def poradie_katalogu(st: dict, cls) -> list[dict]:
    """Patch 281 (Tvorca 17.12 voľba „Hneď po zásobárni, pred ďalšími H1–H4“): s predpisom obnova:poradie-qwen4 idú na
    triede najprv hypotézy z `pred` (H5, H6), potom hypotézy učiteľa Qwen4 v poradí zásobárne, potom ostatné v
    doterajšom poradí. Hypotézy, ktoré sa na triedu nehodia (hodi_sa), sa vynechajú."""
    from evo.engine import oblasti as OB
    zak = [h for h in _poradie_pred_281(st, cls) if hodi_sa(h, cls)]
    if OB.je_oblast(cls) and H.predpis_aktualny(REBRIK):          # patch 282: na stupni najprv krátke reťaze
        zak = [h for h in zak if h.get("skladac")] + [h for h in zak if not h.get("skladac")]
    p = H.predpis_aktualny(PORADIE_Q4)
    if p and cls is not None:
        pred = [hid for hid in p["pravidlo"].get("pred", [])]
        prve = sorted([h for h in zak if h["id"] in pred], key=lambda h: pred.index(h["id"]))
        q4 = [h for h in zak if h.get("qwen4") and h not in prve]
        zak = prve + q4 + [h for h in zak if h not in prve and h not in q4]
    if H.predpis_aktualny(ODMENA):               # patch 286: odmena ide na triede prvá
        zak = [h for h in zak if h.get("odmena")] + [h for h in zak if not h.get("odmena")]
    return zak


def dalsia_uloha(st: dict) -> tuple[dict, tuple] | None:
    """Prvá nezavretá (hypotéza, trieda) na tomto základe: najprv celý katalóg na slabine, potom na ďalšej triede.
    Bez aktuálnej diagnostiky len slabina (tú určí až diagnostika v kole). Vyvrátená sa neopakuje."""
    zav = H.closed()
    if not diag_aktualna(st):
        # bez aktuálnej diagnostiky: prvá otvorená hypotéza v starom tvare otázky; ak žiadna, patch 275 - aj tak najprv
        # diagnostika (kolo ju spraví v ceste cls=None), lebo ďalšie triedy bez nej nevidno; „katalóg“ až po diagnostike
        for h in KATALOG:
            if otazka(st["zaklad_id"], h["id"]) not in zav:
                return h, None
        return KATALOG[0], None
    triedy = triedy_podla_slabiny(st["diag"])
    if H.predpis_aktualny(REBRIK):              # patch 282: len aktívne triedy (stupeň sa mohol zmeniť)
        akt = set(aktivne_triedy(st))
        triedy = [c for c in triedy if c in akt]
    pp = H.predpis_aktualny(PRIORITA)
    if pp:                                      # patch 285: oblasti podľa poradia Tvorcu, v nich podľa slabiny
        rad = {o: i for i, o in enumerate(pp["pravidlo"]["poradie"])}
        triedy = sorted(triedy, key=lambda c: rad.get(oblast_triedy(c), len(rad)))
    if H.predpis_aktualny(UCITEL_PRVY):         # patch 282: triedy s otvorenou hypotézou učiteľa idú prvé
        def q4_otvorena(c):
            return any(h.get("qwen4") and otazka_triedy(st, h["id"], c) not in zav for h in poradie_katalogu(st, c))
        prve = [c for c in triedy if q4_otvorena(c)]
        triedy = prve + [c for c in triedy if c not in prve]
    p3 = H.predpis_aktualny(HLBKA3)
    if p3 and p3["pravidlo"].get("h8_prva") and hlbka3_otvorena() and H.predpis_aktualny(ODMENA):
        # patch 287 (voľba Tvorcu: „odmenu H8 na nej spustiť ako prvú“): trieda hĺbky 3 s otvorenou H8 ide pred ostatné
        def h8_otvorena(c):
            return any(h.get("odmena") and otazka_triedy(st, h["id"], c) not in zav for h in poradie_katalogu(st, c))
        prve3 = [c for c in triedy if c[0] == "d3" and h8_otvorena(c)]
        triedy = prve3 + [c for c in triedy if c not in prve3]
    for cls in triedy:
        for h in poradie_katalogu(st, cls):
            if (otazka(st["zaklad_id"], h["id"]) if cls is None else otazka_triedy(st, h["id"], cls)) not in zav:
                return h, cls
    if H.predpis_aktualny(NAVRAT):              # patch 285: katalóg vyčerpaný -> návrat k nevyriešeným
        return navrat_uloha(st, triedy, zav)
    return None


def oblast_triedy(cls) -> str:
    from evo.engine import oblasti as OB
    return OB.rozlož(cls[0])[0] if OB.je_oblast(cls) else "logika"


def _p_otazky(q: str, kk: list) -> float:
    for r in reversed(kk):
        if r.get("udalost") == "koniec" and r.get("otazka") == q:
            hl = (r.get("cisla") or {}).get("hlavna") or []
            return float(hl[4]) if len(hl) > 4 else 1.0
    return 1.0


def navrat_uloha(st: dict, triedy: list, zav: dict) -> tuple[dict, tuple] | None:
    """Patch 285: návrat k-tý k hypotéze, ktorej predchádzajúci beh na tomto základe nevyšiel (nie zavretej Tvorcom):
    najprv triedy v poradí oblastí, v triede najprv tá, ktorá bola najbližšie (najmenšie p hlavnej triedy)."""
    kk = kola()
    for k in range(1, MAX_NAVRAT + 1):
        kand = []
        for ci, cls in enumerate(triedy):
            for hi, h in enumerate(poradie_katalogu(st, cls)):
                q = otazka_triedy(st, h["id"], cls)
                pred = q if k == 1 else f"{q}:navrat{k - 1}"
                if q not in zav or (zav[q].get("kto") == "tvorca") or pred not in zav or f"{q}:navrat{k}" in zav:
                    continue
                if zav[pred].get("kto") == "tvorca":
                    continue
                kand.append((ci, _p_otazky(pred, kk), hi, h, cls))
        if kand:
            ci, _, hi, h, cls = min(kand, key=lambda x: (x[0], x[1], x[2]))
            return {**h, "_navrat": k}, cls
    return None


def potrebna_skuska(st: dict) -> bool:
    """Skúška sa robí raz na základ, len ak je zapečatený predpis obnova:hlbka2 a hĺbka 2 ešte nie je otvorená."""
    if not H.predpis_aktualny(HLBKA2) or hlbka2_otvorena():
        return False
    return not any(r.get("udalost") == "skuska_hlbky2" and r.get("zaklad") == st["zaklad"] for r in kola())


def skuska_hlbky2(st: dict, ops: dict, device: str) -> dict:
    """Patch 272: základ (jadro samo) na dvoch nezávislých nových sadách každej triedy hĺbky 1 (veľkosť z predpisu).
    Podmienka Tvorcu: všetky sady aspoň 90 %. Splnená -> hĺbka 2 sa otvorí (záznam s vetou Tvorcu a dôkazom), nová
    diagnostika zahrnie d2/forma1 a d2/forma0. Nesplnená -> zapíše čísla, na tomto základe sa neopakuje."""
    from evo.engine import meranie as M
    pr = H.predpis_aktualny(HLBKA2)["pravidlo"]
    n, prah, sad = int(pr["n"]), float(pr["min_uspesnost"]), int(pr["sady_na_triedu"])
    cisla, ok = {}, True
    for cls in TRIEDY:
        for i in range(sad):
            seed = 910_000_000 + (int(H.fp([st["zaklad"], list(cls), i, "hlbka2"]), 16) % 20_000) * 10_000
            hl = ops["sady"](n, cls, seed)[0][:n]
            H.register_set(f"obnova:hlbka2:{st['zaklad_id']}:{cls[0]}/forma{cls[1]}:{i + 1}", hl)
            b = ops["lampy"](st["zaklad"], hl, device)
            M.zapis(f"obnova:hlbka2:{st['zaklad_id']}:{cls[0]}/forma{cls[1]}:{i + 1}", H.fp([x["prompt"] for x in hl])[:16],
                    f"{cls[0]}/forma{cls[1]}", b.count("1"), len(hl))
            cisla[f"{cls[0]}/forma{cls[1]}:{i + 1}"] = [b.count("1"), len(hl)]
            ok &= len(hl) >= n and b.count("1") >= prah * len(hl)
    zapis_kolo({"udalost": "skuska_hlbky2", "zaklad": st["zaklad"], "vysledok": "splnena" if ok else "nesplnena",
                "cisla": cisla, "podmienka": f"každá z {sad} sád po {n} pre d1/forma1 aj d1/forma0 aspoň {prah:.0%}"})
    if ok:
        H._append(H.ROZ, {"otazka": OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca",
                          "preco": f"podmienená veta Tvorcu 13.12 19:31 „pokial sa jadro prepracuje mozeme otvorit hlbku 2“ "
                                   f"(voľba „Obe d1 triedy ≥ 90 %“) - podmienka splnená na základe {st['zaklad_id']}: {cisla}",
                          "kedy": H._now()})
        st["legacy"] = st.get("legacy") if (st.get("legacy") or {}).get("zaklad") == st["zaklad"] else (
            {"zaklad": st["zaklad"], "trieda": list(triedy_podla_slabiny(st["diag"])[0])} if st.get("diag") and
            st.get("diag_zaklad") == st["zaklad"] else None)
        st["diag_zaklad"] = None                 # nová diagnostika so zahrnutou hĺbkou 2
        uloz(st)
        sprava(f"hĺbka 2 OTVORENÁ podľa podmienky Tvorcu: základ {st['zaklad_id']} {cisla}", "bezi")
    else:
        sprava(f"skúška hĺbky 2 na {st['zaklad_id']}: nesplnená {cisla} - hĺbka 2 ostáva zavretá", "bezi")
    return {"vysledok": "splnena" if ok else "nesplnena", "cisla": cisla}


def potrebne_stupne(st: dict) -> list[str]:
    """Patch 282: oblasti, ktorých aktuálny stupeň ešte nebol skúšaný na tomto základe (raz na základ a stupeň)."""
    from evo.engine import oblasti as OB
    if not H.predpis_aktualny(REBRIK) or not oblasti_otvorene():
        return []
    out = []
    for ob in OB.OBLASTI:
        sp = stupen(ob, st)
        if sp < OB.STUPNE and not any(r.get("udalost") == "skuska_stupna" and r.get("zaklad") == st["zaklad"] and
                                      r.get("oblast") == ob and r.get("stupen") == sp for r in kola()):
            out.append(ob)
    return out


def skuska_stupna(st: dict, ob: str, ops: dict, device: str) -> dict:
    """Patch 282: základ (jadro samo) na nezávislých nových sadách oboch foriem aktuálneho stupňa (veľkosť, počet a prah
    z predpisu obnova:rebrik - ako podmienka hĺbky 2). Splnená -> ďalší stupeň, nová diagnostika. Nesplnená -> čísla,
    na tomto základe a stupni sa neopakuje."""
    from evo.engine import meranie as M
    from evo.engine import oblasti as OB
    pr = H.predpis_aktualny(REBRIK)["pravidlo"]
    n, prah, sad = int(pr["n"]), float(pr["min_uspesnost"]), int(pr["sady_na_triedu"])
    sp = stupen(ob, st)
    meno = OB.meno_triedy(ob, sp)
    cisla, ok = {}, True
    for fmt in (1, 0):
        for i in range(sad):
            seed = 930_000_000 + (int(H.fp([st["zaklad"], meno, fmt, i, "stupen"]), 16) % 20_000) * 10_000
            hl = ops["sady"](n, (meno, fmt), seed)[0][:n]
            H.register_set(f"obnova:stupen:{st['zaklad_id']}:{meno}/forma{fmt}:{i + 1}", hl)
            b = ops["lampy"](st["zaklad"], hl, device)
            M.zapis(f"obnova:stupen:{st['zaklad_id']}:{meno}/forma{fmt}:{i + 1}", H.fp([x["prompt"] for x in hl])[:16],
                    f"{meno}/forma{fmt}", b.count("1"), len(hl))
            cisla[f"{meno}/forma{fmt}:{i + 1}"] = [b.count("1"), len(hl)]
            ok &= len(hl) >= n and b.count("1") >= prah * len(hl)
    zapis_kolo({"udalost": "skuska_stupna", "zaklad": st["zaklad"], "oblast": ob, "stupen": sp,
                "vysledok": "splnena" if ok else "nesplnena", "cisla": cisla,
                "podmienka": f"každá z {sad} sád po {n} pre {meno}/forma1 aj forma0 aspoň {prah:.0%}"})
    if ok:
        st.setdefault("stupne", {})[ob] = sp + 1
        st["diag_zaklad"] = None                # nová diagnostika na vyššom stupni
        uloz(st)
        sprava(f"{ob}: stupeň {sp} zvládnutý na základe {st['zaklad_id']} {cisla} - ďalej stupeň {sp + 1}", "bezi")
    else:
        sprava(f"{ob}: skúška stupňa {sp} na {st['zaklad_id']} nesplnená {cisla}", "bezi")
    return {"oblast": ob, "stupen": sp, "vysledok": "splnena" if ok else "nesplnena", "cisla": cisla}


def dalsia_hypoteza(st: dict) -> dict | None:
    u = dalsia_uloha(st)
    return u[0] if u else None


def bateria_horsie(zaklad: dict, kopia: dict, pravidlo, porovnaj=None) -> list[tuple[str, float]]:
    """Metriky batérie, ktoré na kópii klesli podľa zapečateného pravidla.
    Patch 263 (Tvorca 12.12 21:58 „Mozes tvoj navrh sa mi paci aplikuj.“): typ „vyznamny_pokles“ = ako sudca
    (abilities.compare: párovo McNemar na tých istých úlohách, Holm cez všetky metriky, posun preferencie sa nepočíta).
    Starý tvar {"max_pokles_bodov": N} (alebo samotné číslo) = pokles o N a viac bodov."""
    if isinstance(pravidlo, dict) and pravidlo.get("typ") == "vyznamny_pokles":
        if porovnaj is None:
            from evo.engine import abilities as A
            porovnaj = A.compare
        worse = porovnaj(zaklad, kopia, float(pravidlo.get("alfa", 0.05)), "replicate")["worse"]
        return [(m, round(((kopia[m] or {}).get("accuracy", 0) - (zaklad[m] or {}).get("accuracy", 0)) * 100, 1))
                for m in sorted(worse)]
    limit = pravidlo["max_pokles_bodov"] if isinstance(pravidlo, dict) else pravidlo
    out = []
    for m in sorted(set(zaklad) & set(kopia)):
        a, b = (zaklad[m] or {}).get("accuracy"), (kopia[m] or {}).get("accuracy")
        if a is None or b is None:
            continue
        d = round((b - a) * 100, 1)
        if d <= -limit:
            out.append((m, d))
    return out


def pravidlo_baterie_text(b) -> str:
    if isinstance(b, dict) and b.get("typ") == "vyznamny_pokles":
        return f"žiadna metrika nie je významne horšia (párovo, Holm, alfa {b.get('alfa', 0.05)}, ako sudca)"
    return f"žiadna metrika neklesne o {b['max_pokles_bodov'] if isinstance(b, dict) else b} a viac bodov"


def verdikt_vstup(vysledok: dict, horsie: list, max_strata: int) -> dict:
    """Batéria je doplnok kontroly: ak niečo kleslo nad limit, kontrola zlyhá (verdikt cez historia.close_run)."""
    v = json.loads(json.dumps(vysledok))
    v["kontrola"]["doplnok"] = {"bateria_horsie": horsie, "zlyhal": bool(horsie)}
    if horsie:
        v["kontrola"]["strata"] = max(int(v["kontrola"].get("strata", 0)), max_strata + 1)
    return v


# ----------------------------------------------------------------------------------------------- skutočné operácie

def _tok():
    ds = json.load(open("evo/engine/evo_state.json"))["best_known"]["dataset"]
    return f"{ds}/tokenizer.json"


def _uvolni():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def lampy(path: str, items: list[dict], device: str = "cuda") -> str:
    """Jadro samo (bez overovača): 1/0 na úlohu podľa lámp (ako plány 170M). Patch 281: úlohy matematiky
    a programovania - výber možnosti po vlastnom myslení jadra (evo.engine.oblasti.lampy)."""
    from evo.engine import oblasti as OB
    if items and items[0].get("kind") in OB.OBLASTI:
        try:
            return OB.lampy(path, items, device)
        finally:
            _uvolni()
    from evo.engine import classes as K
    from evo.engine import samooprava as S
    from evo.learning import skills
    t0 = S.TRUNK
    try:
        S.TRUNK = path
        think, model, tok = S._core_think(device)
        ths = [think(it, "") for it in items]
        ctx = [{**it, "prompt": it["prompt"] + "\n<think>" + t + "</think>", "sep": ""} for it, t in zip(items, ths)]
        picks = skills.score_options(model, tok, ctx, device, batch=8)
        out = K.lamp_columns(items, ths, "".join(str(int(p == it["answer"])) for p, it in zip(picks, items)))["correct_hybrid"]
        model = think = None
        return out
    finally:
        S.TRUNK = t0
        _uvolni()


def sady(n_h: int, cls: tuple, seed: int) -> tuple[list, list, list]:
    from evo.engine import noc as N
    from evo.engine import validacia as V
    from evo.engine import oblasti as OB
    avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
    if OB.je_oblast(cls):                    # patch 281: hlavná trieda z oblasti, kontrola d0 a validácia nástroja ako doteraz
        hl = OB.fresh_set(cls[0], cls[1], n_h, seed, avoid, seen)
    else:
        hl = N.fresh_set(cls[0], cls[1], n_h, seed, avoid, seen)
    ko = N.fresh_set("d0", cls[1], n_h, seed + 3_000_000, avoid, seen | {H.item_hash(i["prompt"]) for i in hl})
    used = seen | {H.item_hash(i["prompt"]) for i in hl + ko}
    vcls = ("d1", cls[1]) if OB.je_oblast(cls) else cls
    vit = [it for it in N.fresh_set(vcls[0], vcls[1], 60, seed + 6_000_000, avoid, used) if V.usable(it)][:V.N]
    return hl, ko, vit


def diagnostika(zaklad: str, device: str = "cuda") -> dict:
    """Jadro samo na nových úlohách každej triedy - len čísla, žiadny verdikt."""
    from evo.engine import meranie as M
    from evo.engine import noc as N
    out = {}
    for ci, cls in enumerate(aktivne_triedy()):
        seed = 960_000_000 + (int(H.fp([zaklad, ci, time.time_ns()]), 16) % 20_000) * 10_000
        avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
        from evo.engine import oblasti as OB
        items = (OB.fresh_set if OB.je_oblast(cls) else N.fresh_set)(cls[0], cls[1], N_DIAG, seed, avoid, seen)
        bity = lampy(zaklad, items, device)
        sfp = H.register_set(f"obnova:diag:{zid(zaklad)}:{cls[0]}/forma{cls[1]}", items)
        M.zapis(f"obnova:diag:{zid(zaklad)}", sfp, f"{cls[0]}/forma{cls[1]}", bity.count("1"), len(items))
        out[f"{cls[0]}/forma{cls[1]}"] = {"spravne": bity.count("1"), "n": len(items)}
    return out


def slabina(diag: dict) -> tuple[str, int]:
    k = min(diag, key=lambda x: diag[x]["spravne"] / max(1, diag[x]["n"]))
    c, f = k.split("/forma")
    return c, int(f)


def bateria(path: str, device: str = "cuda", zachyt: set | None = None, n: int = 200) -> dict:
    """Batéria sudcu (vzorka replicate, 200 na metriku). `zachyt` dostane prompty úloh sudcu (opakovanie ich vylúči)."""
    from evo.engine import abilities as A
    from evo.learning import skills
    orig = skills.item

    def rec(kind, seed, fmt=0):
        it = orig(kind, seed, fmt)
        if zachyt is not None:
            zachyt.add(it["prompt"])
        return it
    skills.item = rec
    try:
        b = A.measure(path, _tok(), n, device=device, sample="replicate")
    finally:
        skills.item = orig
        _uvolni()
    return {m: {"accuracy": r.get("accuracy"), "correct": r.get("correct")} for m, r in b.items()}   # patch 263: aj úlohy


PLAN_D2 = [("d2", 1), ("d2", 0)]
PLAN_D3 = [("d3", 1), ("d3", 0)]


def zber_retazi(zaklad: str, out_dir: Path, device: str = "cuda", plan: list | None = None, ciel: int = 3000,
                limit_min: int = 150) -> int:
    """Vlastné reťaze základu, ktoré overovač prijal bez opravy (ako materiál fe223940). Patch 276: `plan` triedy
    (PLAN_D2 pre hĺbku 2 - Tvorca 14.12 14:06 „Ano“ na doplnenie hĺbky 2 do zberu vlastných reťazí)."""
    from evo.engine import noc as N
    from evo.engine import samooprava as S
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start, t0 = time.time(), S.TRUNK
    S.TRUNK = zaklad
    try:
        think, model, tok = S._core_think(device)
        avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
        plan = plan or [("d1", 1), ("d1", 1), ("d1", 0), ("d0", 1)]
        kept, used, k = 0, [], 0
        with (out_dir / "material.jsonl").open("w", encoding="utf-8") as o:
            while kept < ciel and time.time() - t_start < limit_min * 60:
                cls, fmt = plan[k % len(plan)]
                items = N.fresh_set(cls, fmt, 50, 980_000_000 + k * 100_000 + (int(H.fp(zaklad), 16) % 1000) * 1_000_000, avoid, seen)
                k += 1
                for it in items:
                    seen.add(H.item_hash(it["prompt"]))
                    used.append(it)
                    r = S.solve(it, think)
                    if r["stav"] == "overovač prijal myslenie jadra" and S.fits(it, r["myslenie"]):
                        o.write(json.dumps({"lang": it["lang"], "prompt": it["prompt"],
                                            "text": "<think>" + r["myslenie"] + "</think>" + it["options"][it["answer"]],
                                            "source": "obnova-vlastne-retaze", "topic": "conflict", "trieda": f"{cls}/forma{fmt}"},
                                           ensure_ascii=False) + "\n")
                        kept += 1
        H.register_set(f"obnova:zber:{zid(zaklad)}" + ("" if plan is None else ":" + "+".join(f"{c}f{f}" for c, f in plan)), used)
        del model, think
        return kept
    finally:
        S.TRUNK = t0
        _uvolni()


def zber_opakovania(zaklad: str, out_dir: Path, druhy: list[str], sudca: set, device: str = "cuda") -> int:
    """Vlastné správne odpovede základu na schopnosti batérie (opakovanie proti zabúdaniu), bez úloh sudcu."""
    from evo.learning import skills
    from nova.generate import load_checkpoint_model
    from nova.tokenizer import NovaTokenizer
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = NovaTokenizer.load(_tok())
    model, _ = load_checkpoint_model(zaklad)
    model = model.float().to(device).eval()
    seen = H.seen_items()
    used, kept = [], 0
    with (out_dir / "material.jsonl").open("w", encoding="utf-8") as o:
        for di, kind in enumerate(druhy):
            for fmt in (0, 1):
                items = []
                for i in range(N_OPAK * 3):
                    try:
                        it = skills.item(kind, 990_000_000 + di * 1_000_000 + fmt * 400_000 + i, fmt)
                    except Exception:
                        break
                    if it["prompt"] in sudca or H.item_hash(it["prompt"]) in seen:
                        continue
                    items.append(it)
                    if len(items) >= N_OPAK:
                        break
                if not items:
                    continue
                picks = skills.score_options(model, tok, items, device, batch=8)
                for it, p in zip(items, picks):
                    used.append(it)
                    if p == it["answer"]:
                        o.write(json.dumps({"lang": it["lang"], "prompt": it["prompt"], "text": it["options"][it["answer"]],
                                            "source": "obnova-opakovanie", "topic": kind}, ensure_ascii=False) + "\n")
                        kept += 1
    H.register_set(f"obnova:opakovanie:{zid(zaklad)}", used)
    model = None
    _uvolni()
    return kept


def zber_skladaca(zaklad: str, out_dir: Path, cls: tuple, device: str = "cuda", ciel: int = N_SKLADAC) -> int:
    """Patch 282: nové úlohy triedy (aktuálny stupeň, rôzne tvary otázky) s krátkou reťazou zo skladača mimo jadra;
    prijatá len overená úloha, reťaz končiaca správnou odpoveďou a krátka pre myslenie jadra (CAP)."""
    from evo.engine import noc as N
    from evo.engine import oblasti as OB
    from evo.engine import samooprava as S
    from nova.tokenizer import NovaTokenizer
    tok = NovaTokenizer.load(_tok())
    out_dir.mkdir(parents=True, exist_ok=True)
    avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
    used, kept, i = [], 0, 0
    seed0 = 950_000_000 + (int(H.fp([zaklad, list(cls)]), 16) % 20_000) * 10_000
    formy = sorted(OB.TVARY)
    with (out_dir / "material.jsonl").open("w", encoding="utf-8") as o:
        while kept < ciel and i < 50 * ciel:
            fmt = formy[i % len(formy)]
            it = OB.item(cls[0], seed0 + i, fmt)
            i += 1
            base = it.get("base_prompt") or it["prompt"]
            if it["prompt"] in avoid or H.item_hash(it["prompt"]) in seen or H.item_hash(base) in seen or not OB.over(it):
                continue
            r = OB.retaz(it)
            if not r or len(tok.encode(r)) > S.CAP - 2:
                continue
            seen.add(H.item_hash(it["prompt"]))
            used.append(it)
            o.write(json.dumps({"lang": it["lang"], "prompt": it["prompt"], "text": "<think>" + r + "</think>" +
                                it["options"][it["answer"]], "source": "obnova-skladac", "topic": it["kind"],
                                "trieda": f"{cls[0]}/forma{fmt}"}, ensure_ascii=False) + "\n")
            kept += 1
    H.register_set(f"obnova:skladac:{zid(zaklad)}:{cls[0]}", used)
    return kept


def trening(zaklad: str, out: str, materialy: list[str], h: dict) -> bool:
    cmd = [".venv/bin/python", "-m", "evo.learning.package_train", "--init", zaklad, "--out", out,
           "--material", ",".join(materialy), "--steps", str(h["steps"]), "--lr", str(h["lr"]), "--rank", str(h["rank"])]
    if h.get("odmena"):                          # patch 286: učenie s odmenou, materiál je kotva
        cmd = [".venv/bin/python", "-m", "evo.learning.odmena", "--init", zaklad, "--out", out, "--ulohy", h["_ulohy"],
               "--material", ",".join(materialy), "--steps", str(h["steps"]), "--lr", str(h["lr"]), "--rank", str(h["rank"]),
               "--skupina", str(h["skupina"]), "--na-krok", str(h["na_krok"]), "--teplota", str(h["teplota"]),
               "--kotva", str(h["kotva"]), "--limit-min", str(h["limit_min"])]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": "."})
    zapis_kolo({"udalost": "trening_log", "rc": r.returncode,
                "koniec": [l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l][-6:]})
    return r.returncode == 0 and Path(out).exists()


def zber_odmeny(zaklad: str, out_dir: Path, cls: tuple, device: str = "cuda", ciel: int = N_ODMENA) -> int:
    """Patch 286: nové úlohy triedy pre učenie s odmenou (bez prieniku s registrom sád, zapíšu sa doň). Jadro na nich
    píše vlastné pokusy, odmenu dá meranie - úlohy nemajú riešenie, len zadanie, možnosti a správnu odpoveď na meranie."""
    from evo.engine import noc as N
    from evo.engine import oblasti as OB
    out_dir.mkdir(parents=True, exist_ok=True)
    avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
    seed = 920_000_000 + (int(H.fp([zaklad, list(cls), "odmena"]), 16) % 1000) * 1_000_000
    items = (OB.fresh_set if OB.je_oblast(cls) else N.fresh_set)(cls[0], cls[1], ciel, seed, avoid, seen)
    with (out_dir / "ulohy.jsonl").open("w", encoding="utf-8") as o:
        for it in items:
            o.write(json.dumps(it, ensure_ascii=False, default=str) + "\n")
    H.register_set(f"obnova:odmena:{zid(zaklad)}:{cls[0]}/forma{cls[1]}", items)
    return len(items)


def zber_chyb(zaklad: str, out_dir: Path, cls: tuple, device: str = "cuda", ciel: int = N_CHYBY,
              limit_min: int = CHYBY_MIN) -> int:
    """Patch 266: úlohy slabej triedy, ktoré základ sám nevyriešil (overovač neprijal jeho myslenie), ale overovač
    opravil začiatok a riešenie sedí. Len nové úlohy (bez prieniku s registrom sád), len trieda slabiny.
    Do `stav.json` zapíše počty stavov - koľko chýb sa dalo opraviť a koľko nie (pamäť experimentu)."""
    from evo.engine import noc as N
    from evo.engine import samooprava as S
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start, t0 = time.time(), S.TRUNK
    S.TRUNK = zaklad
    pocty: dict[str, int] = {}
    try:
        think, model, tok = S._core_think(device)
        avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
        kept, used, k = 0, [], 0
        with (out_dir / "material.jsonl").open("w", encoding="utf-8") as o:
            while kept < ciel and time.time() - t_start < limit_min * 60:
                items = N.fresh_set(cls[0], cls[1], 50, 940_000_000 + k * 100_000 + (int(H.fp([zaklad, list(cls)]), 16) % 1000) * 1_000_000,
                                    avoid, seen)
                k += 1
                if not items:
                    break
                for it in items:
                    seen.add(H.item_hash(it["prompt"]))
                    used.append(it)
                    r = S.solve(it, think)
                    pocty[r["stav"]] = pocty.get(r["stav"], 0) + 1
                    if r["stav"] == "začiatok opravil overovač" and S.fits(it, r["myslenie"]):
                        o.write(json.dumps({"lang": it["lang"], "prompt": it["prompt"],
                                            "text": "<think>" + r["myslenie"] + "</think>" + it["options"][it["answer"]],
                                            "source": "obnova-chyby-overovac", "topic": "conflict",
                                            "trieda": f"{cls[0]}/forma{cls[1]}", "zaciatok": r.get("zaciatok")},
                                           ensure_ascii=False) + "\n")
                        kept += 1
        H.register_set(f"obnova:chyby:{zid(zaklad)}:{cls[0]}/forma{cls[1]}", used)
        (out_dir / "stav.json").write_text(json.dumps({"ulohy": len(used), "prijate": kept, "stavy": pocty,
                                                       "minut": round((time.time() - t_start) / 60, 1)},
                                                      ensure_ascii=False), encoding="utf-8")
        del model, think
        return kept
    finally:
        S.TRUNK = t0
        _uvolni()


def riesenie(it: dict) -> tuple[int, tuple, int] | None:
    """Patch 268: (k, pravidlo, j) pre úlohu hĺbky 1 - pozorovanie k spustí pravidlo, ktorého záver odporuje
    pozorovaniu j. Len zo štruktúry úlohy (nie z jadra). Pri viacerých možnostiach tá, ktorá sedí na správnu možnosť."""
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    spravna = it["options"][it["answer"]].lower()
    for a, b in it["struct"]["rules"]:
        a, b = (a[0], bool(a[1])), (b[0], bool(b[1]))
        for k, fk in enumerate(facts, 1):
            if fk != a:
                continue
            for j, fj in enumerate(facts, 1):
                if j != k and fj == (b[0], not b[1]) and f"lamp {a[0].lower()} " in spravna and f"lamp {b[0].lower()} " in spravna:
                    return k, (a, b), j
    return None


def riesenie_k(it: dict, max_krokov: int = 3) -> tuple[int, list, int] | None:
    """Patch 274: (k, [pravidlá], j) pre úlohu ľubovoľnej hĺbky do max_krokov - z pozorovania k cez reťaz pravidiel
    k záveru, ktorému odporuje pozorovanie j. Len zo štruktúry úlohy; najkratšia cesta, ktorá sedí na správnu možnosť."""
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    rules = [((a[0], bool(a[1])), (b[0], bool(b[1]))) for a, b in it["struct"]["rules"]]
    spravna = it["options"][it["answer"]].lower()
    for krokov in range(1, max_krokov + 1):
        for k, fk in enumerate(facts, 1):
            if f"lamp {fk[0].lower()} " not in spravna:
                continue
            cesty = [[r] for r in rules if r[0] == fk]
            for _ in range(krokov - 1):
                cesty = [c + [r] for c in cesty for r in rules if r[0] == c[-1][1] and r not in c]
            for c in cesty:
                z = c[-1][1]
                for j, fj in enumerate(facts, 1):
                    if j != k and fj == (z[0], not z[1]) and f"lamp {z[0].lower()} " in spravna:
                        return k, c, j
    return None


def retaz(it: dict) -> str | None:
    """Reťaz v tvare, ktorý jadro samo píše (vzorky materiálu obnova-vlastne-retaze); od patchu 274 aj pre hĺbku 2+."""
    r = riesenie_k(it)
    if r is None:
        return None
    k, c, j = r
    s = lambda x: "on" if x else "off"
    a = c[0][0]
    out = f"({k}) lamp {a[0]} is {s(a[1])}; "
    for x, y in c:
        out += f"by the rule if lamp {x[0]} is {s(x[1])}, lamp {y[0]} is {s(y[1])}, so lamp {y[0]} is {s(y[1])}; "
    z = c[-1][1]
    return out + f"({j}) lamp {z[0]} is {s(not z[1])} - they contradict."


def vzor_ulohy(it: dict) -> dict:
    """Vlastnosti úlohy, podľa ktorých sa hľadá vzor chýb (nič z odpovede jadra)."""
    r = riesenie_k(it)
    f = it["struct"]["facts"]
    out = {"pozorovania": len(f), "pravidla": len(it["struct"]["rules"])}
    if r:
        k, c, j = r
        a, b = c[0][0], c[-1][1]
        out.update({"zaciatok": k, "koniec": j, "poradie": "zaciatok_skor" if k < j else "zaciatok_neskor",
                    "vzdialenost": abs(j - k), "zaciatok_stav": "on" if a[1] else "off", "zaver_stav": "on" if b[1] else "off",
                    "zaciatok_posledny": k == len(f)})
    return out


def _wilson_dole(x: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = x / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5) / d


def vyber_vzoru(zaznamy: list[tuple[dict, bool]], min_n: int = VZOR_MIN_N) -> dict:
    """Z (vlastnosti, správne?) vyberie vlastnosti, pri ktorých základ chybuje významne častejšie než celkovo:
    dolná Wilsonova hranica chybovosti nad celkovou chybovosťou, aspoň min_n úloh. Zoradené od najhoršej."""
    n = len(zaznamy)
    zle = sum(1 for _, ok in zaznamy if not ok)
    celkom = zle / n if n else 0.0
    skup: dict[str, list[int]] = {}
    for v, ok in zaznamy:
        for kl, hod in v.items():
            if kl in ("pozorovania", "pravidla") or kl.startswith("zaciatok") or kl in ("koniec", "poradie", "vzdialenost", "zaver_stav"):
                c = skup.setdefault(f"{kl}={hod}", [0, 0])
                c[0] += 1
                c[1] += 0 if ok else 1
    kand = []
    for kl, (m, x) in skup.items():
        if m >= min_n and _wilson_dole(x, m) > celkom:
            kand.append({"vzor": kl, "n": m, "chyby": x, "chybovost": round(x / m, 3), "wilson_dole": round(_wilson_dole(x, m), 3)})
    kand.sort(key=lambda c: (-c["wilson_dole"], c["vzor"]))
    return {"n": n, "chyby": zle, "chybovost": round(celkom, 3), "vzory": kand[:2]}


def sedi_vzor(it: dict, vzory: list[dict]) -> bool:
    v = vzor_ulohy(it)
    return any(str(v.get(x["vzor"].split("=", 1)[0])) == x["vzor"].split("=", 1)[1] for x in vzory)


def zber_vzoru(zaklad: str, out_dir: Path, cls: tuple, device: str = "cuda", n_diag: int = N_VZOR_DIAG,
               ciel: int = N_VZOR) -> int:
    """Patch 268: 1) jadro samo na n_diag nových úlohách triedy -> vzor chýb (zápis do registra vzorov prieskumu);
    2) hľadanie nových úloh s týmto vzorom v generátore; 3) reťaz zo štruktúry, prijatá len ak ju overovač uzná.
    Bez významného vzoru materiál nevznikne (0) a hypotéza sa zavrie ako vyvrátená - nič sa nehádže."""
    from evo.engine import noc as N
    from evo.engine import samooprava as S
    out_dir.mkdir(parents=True, exist_ok=True)
    avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
    base = 930_000_000 + (int(H.fp([zaklad, list(cls), "vzor"]), 16) % 1000) * 1_000_000
    diag = N.fresh_set(cls[0], cls[1], n_diag, base, avoid, seen)
    H.register_set(f"obnova:vzor-diag:{zid(zaklad)}:{cls[0]}/forma{cls[1]}", diag)
    seen |= {H.item_hash(i["prompt"]) for i in diag}
    bity = lampy(zaklad, diag, device)
    vyber = vyber_vzoru([(vzor_ulohy(it), b == "1") for it, b in zip(diag, bity)])
    try:
        from evo.engine import prieskum as PR
        for v in vyber["vzory"]:
            PR.vzor(f"obnova {zid(zaklad)}: základ chybuje pri {v['vzor']} ({v['chyby']}/{v['n']}, celkovo {vyber['chybovost']})",
                    f"{cls[0]}/forma{cls[1]}", [it["prompt"] for it, b in zip(diag, bity) if b == "0" and sedi_vzor(it, [v])],
                    "obnova:H6-vzor")
    except Exception:
        pass
    kept, used, k = 0, [], 0
    with (out_dir / "material.jsonl").open("w", encoding="utf-8") as o:
        while vyber["vzory"] and kept < ciel and k < 400:
            items = N.fresh_set(cls[0], cls[1], 200, base + 500_000 + k * 50_000, avoid, seen)
            k += 1
            if not items:
                break
            for it in items:
                seen.add(H.item_hash(it["prompt"]))
                if not sedi_vzor(it, vyber["vzory"]):
                    continue
                t = retaz(it)
                if t is None or not S.fits(it, t):
                    continue
                used.append(it)
                o.write(json.dumps({"lang": it["lang"], "prompt": it["prompt"], "text": "<think>" + t + "</think>" + it["options"][it["answer"]],
                                    "source": "obnova-vzor-skladac", "topic": "conflict", "trieda": f"{cls[0]}/forma{cls[1]}",
                                    "vzor": [v["vzor"] for v in vyber["vzory"]]}, ensure_ascii=False) + "\n")
                kept += 1
                if kept >= ciel:
                    break
    H.register_set(f"obnova:vzor:{zid(zaklad)}:{cls[0]}/forma{cls[1]}", used)
    (out_dir / "stav.json").write_text(json.dumps({**vyber, "prijate": kept, "povod": ZDROJ_VZORU}, ensure_ascii=False),
                                       encoding="utf-8")
    return kept


def text_verdiktu(rr: dict, horsie: list, dk: int) -> str:
    """Patch 266: pri páde batérie povie príčinu (batéria), nie „kontrola stratila max+1“ (to je len vstup do close_run)."""
    st_ = [m for m, _ in horsie if str(m).startswith("stráž hĺbky")]
    bat = [m for m, _ in horsie if not str(m).startswith("stráž hĺbky")]
    if st_ and not bat:
        return f"{st_[0]}: stratila nad limit (kontrola d0 stratila {dk})"
    if horsie:
        return f"batéria: {len(bat)} metrík horšie podľa pravidla" + (f"; {st_[0]} nad limit" if st_ else "") + \
            f" (kontrola d0 stratila {dk})"
    return rr["preco"]


SKUTOCNE = {"zber_odmeny": zber_odmeny, "zber_skladaca": zber_skladaca, "diagnostika": diagnostika, "bateria": bateria, "zber_retazi": zber_retazi, "zber_chyb": zber_chyb,
            "zber_vzoru": zber_vzoru,
            "zber_opakovania": zber_opakovania, "trening": trening, "lampy": lampy, "sady": sady}


# ----------------------------------------------------------------------------------------------- potvrdenie (patch 265)

def cakajuce_potvrdenie(st: dict) -> dict | None:
    """Prijatá kópia, ktorá ešte nemá potvrdenie na druhej sade (aj kópia z kola, ktoré začalo pred patchom 265)."""
    p = st.get("prijate") or []
    return p[-1] if p and not p[-1].get("potvrdenie") else None


def _trieda_kola(e: dict) -> tuple[str, int]:
    if e.get("trieda"):
        return tuple(e["trieda"])
    from evo.engine import meranie as M
    h = [m for m in M.merania().values() if m.get("beh") == f"{e['otazka']}:hlavna"]
    c, f = (h[-1]["hlbka"] if h else "d1/forma1").split("/forma")
    return c, int(f)


def potvrdenie(st: dict, e: dict, ops: dict, validuj, device: str, pu: dict) -> str:
    """Tvorca 12.12 22:28 „Cieľ je kvalita a učenie … jadro musí mať poriadny základ“, 22:29 „Áno“: kópia sa stane
    základom, len ak prejde aj druhé meranie na úplne novej sade (cieľ + d0, rovnaké zapečatené pravidlá).
    Inak „neoverené“: základ ostáva predchádzajúci a hypotéza sa na ňom zavrie."""
    from evo.engine import meranie as M
    predtym = e.get("predtym") or (st["prijate"][-2]["kopia"] if len(st["prijate"]) > 1 else KMEN)
    cls = _trieda_kola(e)
    q2 = e["otazka"] + ":potvrdenie"
    hotovo = [b for b in H._read(H.BEHY) if b.get("otazka") == q2 and b.get("verdikt")]
    if hotovo:
        verdikt = hotovo[-1]["verdikt"]
    else:
        pc = next((p for p in H.open_precommits().values() if p["otazka"] == q2), None)
        if pc is None:
            pc, why = H.precommit_balik(
                q2, "postup", {"postup": "základ " + zid(predtym)}, {"postup": "prijatá kópia " + zid(e["kopia"])},
                pu["odtlacok"], ocakava="to isté pravidlo ako pri prijatí, na druhej úplne novej sade",
                vyvrati="ktorákoľvek podmienka pravidla na druhej sade nesplnená",
                dovod_novy=f"potvrdenie kópie {zid(e['kopia'])} pred prijatím za základ (Tvorca 12.12 22:29)",
                hypoteza=q2, kopia=e["kopia"], zaklad_cesta=predtym)
            if pc is None:
                raise RuntimeError("pre-commit potvrdenia odmietnutý: " + "; ".join(why))
        seed = 890_000_000 + (int(H.fp([q2, time.time_ns()]), 16) % 20_000) * 10_000
        prve = [m for m in M.merania().values() if m.get("beh") == f"{e['otazka']}:hlavna"]   # patch 270: rovnaká veľkosť
        n_h = int(prve[-1]["n"]) if prve else N_MER
        hl, ko, vit = ops["sady"](n_h, cls, seed)
        ko = ko[:N_MER]
        val = validuj(vit) if validuj else _validuj(vit)
        H.register_set(f"{q2}:validacia", vit)
        ok, why = H.pust(pc["id"], hl + ko, {x: val[x] for x in ("n", "kanarik", "paka")})
        if not ok:
            raise RuntimeError("potvrdenie: " + "; ".join(why))
        pair = lambda a, b: (sum(x == "0" and y == "1" for x, y in zip(a, b)), sum(x == "1" and y == "0" for x, y in zip(a, b)))
        zh, kh = ops["lampy"](predtym, hl, device), ops["lampy"](e["kopia"], hl, device)
        zk, kk = ops["lampy"](predtym, ko, device), ops["lampy"](e["kopia"], ko, device)
        uh, dh = pair(zh, kh)
        uk, dk = pair(zk, kk)
        sh = [x for x in H._read(H.SADY) if x["beh"] == pc["id"]][-1]["sada"]
        mh = M.zapis(f"{q2}:hlavna", sh, f"{cls[0]}/forma{cls[1]}", kh.count("1"), len(hl), up=uh, down=dh)
        mk = M.zapis(f"{q2}:kontrola", sh, f"d0/forma{cls[1]}", kk.count("1"), len(ko), up=uk, down=dk)
        rr = H.close_run(pc["id"], q2, sh, M.vysledok(mh["id"], mk["id"], True))
        verdikt = rr["verdikt"]
        e["potvrdenie_cisla"] = {"hlavna": [zh.count("1"), kh.count("1"), uh, dh, mh["p"]], "kontrola": [zk.count("1"), kk.count("1"), uk, dk]}
    if verdikt == "uspech":
        e["potvrdenie"] = "potvrdene"
        st.update(zaklad=e["kopia"], zaklad_id=zid(e["kopia"]), diag=None, diag_zaklad=None)
        sprava(f"potvrdenie {zid(e['kopia'])}: POTVRDENÉ na druhej sade {e.get('potvrdenie_cisla')} - nový základ", "PRIJATE")
    else:
        e["potvrdenie"] = "neoverene"
        if predtym != st.get("zaklad"):           # patch 275: diagnostika sa zahodí len pri zmene základu
            st.update(diag=None, diag_zaklad=None)
        st.update(zaklad=predtym, zaklad_id=zid(predtym))
        H._append(H.ROZ, {"otazka": e["otazka"], "stav": "zavreta", "kto": "dohlad",
                          "preco": f"kópia prešla prvé meranie, ale nie potvrdenie na druhej sade ({verdikt}) - neoverené",
                          "kedy": H._now()})
        sprava(f"potvrdenie {zid(e['kopia'])}: NEOVERENÉ ({verdikt}) {e.get('potvrdenie_cisla')} - základ ostáva {zid(predtym)}", "neoverene")
    uloz(st)
    zapis_kolo({"udalost": "potvrdenie", "otazka": e["otazka"], "kopia": e["kopia"], "vysledok": e["potvrdenie"],
                "cisla": e.get("potvrdenie_cisla")})
    return e["potvrdenie"]


def _validuj(vit):
    from evo.engine import classes as K
    from evo.engine import validacia as V
    return V.check(lambda its, ths: K.lamp_columns(its, ths, "0" * len(its))["correct_hybrid"], vit, V.gold, V.broken)


# ----------------------------------------------------------------------------------------------- jedno kolo

def kolo(ops: dict | None = None, karta=None, certifikat=None, validuj=None, device: str = "cuda") -> dict:
    """Jedno kolo cyklu. ops/karta/certifikat/validuj sa dajú nahradiť (sondy, testy)."""
    from evo.engine import meranie as M
    from evo.engine import plan as P
    ops = {**SKUTOCNE, **(ops or {})}
    karta = karta or P._karta_zamok
    certifikat = certifikat or P._certifikat
    if STOP.exists():
        return {"stav": "STOP_OBNOVA"}
    if H.OTAZKA_170M in H.closed():
        return {"stav": "stoji", "preco": "trening-170m je zavretá - cyklus zastavil Tvorca"}
    st = stav()
    if st.get("stav") == "katalog" and dalsia_hypoteza(st) is not None:     # patch 266: katalóg sa rozšíril
        h0 = dalsia_hypoteza(st)
        bez_diag = not diag_aktualna(st)
        st.update(stav="bezi", preco="")
        uloz(st)
        why = "chýbala diagnostika základu (patch 275)" if bez_diag else "katalóg rozšírený"
        zapis_kolo({"udalost": "obnovenie", "zaklad": st["zaklad"], "hypoteza": h0["id"], "preco": why})
        sprava(f"cyklus pokračuje na základe {st['zaklad_id']}: " +
               ("najprv diagnostika základu, potom ďalšia otvorená trieda" if bez_diag else f"katalóg rozšírený o {h0['id']}"), "bezi")
    if st.get("stav") != "bezi":
        return {"stav": st.get("stav"), "preco": st.get("preco", "")}
    if H.predpis_aktualny(NAVRAT) and st["zaklad"] != KMEN and not Path(st["zaklad"]).exists():   # patch 285
        st.update(stav="chyba", preco=f"súbor základu {st['zaklad_id']} chýba ({st['zaklad']}) - bez neho sa nedá pokračovať")
        uloz(st)
        sprava(f"STOP - {st['preco']}", "STOP")
        return {"stav": "chyba", "preco": st["preco"]}
    pu, pp = H.predpis_aktualny(UCENIE), H.predpis_aktualny(PRAVIDLA)
    if not pu or not pp:
        return {"stav": "stoji", "preco": "chýba zapečatený predpis obnova:ucenie alebo obnova:pravidla"}
    c = certifikat()
    if c:
        return {"stav": "stoji", "preco": "certifikát neplatí: " + "; ".join(c)}
    e = cakajuce_potvrdenie(st)
    if e is not None:                            # patch 265: najprv potvrdiť prijatú kópiu, až potom na nej stavať
        fh, busy = karta()
        if fh is None:
            return {"stav": "caka", "preco": busy}
        try:
            return {"stav": potvrdenie(st, e, ops, validuj, device, pu), "kopia": e["kopia"]}
        except Exception as ex:
            zapis_kolo({"udalost": "potvrdenie_pad", "kopia": e["kopia"], "preco": f"{type(ex).__name__}: {ex}"})
            if sum(1 for r in kola() if r.get("udalost") == "potvrdenie_pad" and r.get("kopia") == e["kopia"]) >= 2:
                st.update(stav="chyba", preco=f"potvrdenie kópie {zid(e['kopia'])} spadlo druhýkrát - čaká na Tvorcu")
                uloz(st)
            sprava(f"potvrdenie {zid(e['kopia'])}: pád {type(ex).__name__}: {ex}", "chyba")
            return {"stav": "pad", "preco": f"{type(ex).__name__}: {ex}"}
        finally:
            if hasattr(fh, "close"):
                fh.close()
    if potrebna_skuska(st):                    # patch 272: raz na základ - zvládla hĺbka 1 podmienku Tvorcu?
        fh, busy = karta()
        if fh is None:
            return {"stav": "caka", "preco": busy}
        try:
            return {"stav": "skuska_hlbky2", **skuska_hlbky2(st, ops, device)}
        except Exception as ex:
            zapis_kolo({"udalost": "skuska_hlbky2", "zaklad": st["zaklad"], "vysledok": "pad", "preco": f"{type(ex).__name__}: {ex}"})
            sprava(f"skúška hĺbky 2 na {st['zaklad_id']}: pád {type(ex).__name__}: {ex} - na tomto základe sa neopakuje", "chyba")
            return {"stav": "skuska_hlbky2", "vysledok": "pad"}
        finally:
            if hasattr(fh, "close"):
                fh.close()
    for ob in potrebne_stupne(st):             # patch 282: raz na základ a stupeň - zvládlo jadro stupeň?
        fh, busy = karta()
        if fh is None:
            return {"stav": "caka", "preco": busy}
        try:
            return {"stav": "skuska_stupna", **skuska_stupna(st, ob, ops, device)}
        except Exception as ex:
            zapis_kolo({"udalost": "skuska_stupna", "zaklad": st["zaklad"], "oblast": ob, "stupen": stupen(ob, st),
                        "vysledok": "pad", "preco": f"{type(ex).__name__}: {ex}"})
            sprava(f"skúška stupňa {ob} na {st['zaklad_id']}: pád {type(ex).__name__}: {ex} - na tomto základe sa neopakuje", "chyba")
            return {"stav": "skuska_stupna", "vysledok": "pad"}
        finally:
            if hasattr(fh, "close"):
                fh.close()
    u = dalsia_uloha(st)
    if u is None:
        st.update(stav="katalog", preco=f"katalóg vyčerpaný na základe {st['zaklad_id']} - čaká na Tvorcu")
        uloz(st)
        sprava(f"STOP - {st['preco']}", "STOP")
        return {"stav": "katalog"}
    h, cls_pl = u
    if cls_pl is None:                           # nová základňa bez diagnostiky: slabinu určí diagnostika (raz na základ)
        fh, busy = karta()
        if fh is None:
            return {"stav": "caka", "preco": busy}
        try:
            st["diag"], st["diag_zaklad"] = ops["diagnostika"](st["zaklad"], device), st["zaklad"]
            if (st.get("legacy") or {}).get("zaklad") != st["zaklad"]:
                st["legacy"] = {"zaklad": st["zaklad"], "trieda": list(triedy_podla_slabiny(st["diag"])[0])}
            uloz(st)
        except Exception as ex:
            zapis_kolo({"udalost": "diag_pad", "zaklad": st["zaklad"], "preco": f"{type(ex).__name__}: {ex}"})
            if sum(1 for r in kola() if r.get("udalost") == "diag_pad" and r.get("zaklad") == st["zaklad"]) >= 2:
                st.update(stav="chyba", preco=f"diagnostika základu {st['zaklad_id']} spadla druhýkrát - čaká na Tvorcu")
                uloz(st)
            sprava(f"diagnostika {st['zaklad_id']}: pád {type(ex).__name__}: {ex}", "chyba")
            return {"stav": "pad", "preco": f"{type(ex).__name__}: {ex}"}
        finally:
            if hasattr(fh, "close"):
                fh.close()
        u = dalsia_uloha(st)
        if u is None or u[1] is None:            # patch 281: diagnostika nepokryla aktívne triedy - kolo sa nespustí
            return {"stav": "caka", "preco": "po diagnostike"}
        h, cls_pl = u
    q = otazka_triedy(st, h["id"], cls_pl) + (f":navrat{h['_navrat']}" if h.get("_navrat") else "")
    starty = sum(1 for r in kola() if r.get("udalost") == "start" and r.get("otazka") == q)
    konce = sum(1 for r in kola() if r.get("udalost") == "koniec" and r.get("otazka") == q)
    if starty - konce >= 2 and H.predpis_aktualny(NAVRAT):   # patch 285: technická chyba cyklus nezastaví
        zapis_kolo({"udalost": "koniec", "otazka": q, "verdikt": "neplatne", "trieda": f"{cls_pl[0]}/forma{cls_pl[1]}", "cisla": {},
                    "preco": "technická chyba - kolo spadlo druhýkrát; preskočené, cyklus pokračuje (patch 285)",
                    "text": "neplatné - technická chyba, preskočené"})
        H._append(H.ROZ, {"otazka": q, "stav": "zavreta", "kto": "dohlad", "kedy": H._now(),
                          "preco": "technická chyba druhýkrát - preskočené, návrat ju zopakuje (patch 285)"})
        sprava(f"kolo {q}: technická chyba druhýkrát - preskočené, cyklus pokračuje", "chyba")
        return {"stav": "neplatne", "otazka": q, "preco": "technická chyba druhýkrát - preskočené"}
    if starty - konce >= 2:
        st.update(stav="chyba", preco=f"kolo {q} spadlo druhýkrát - technická chyba, čaká na Tvorcu")
        uloz(st)
        sprava(f"STOP - {st['preco']}", "STOP")
        return {"stav": "chyba"}
    fh, busy = karta()
    if fh is None:
        return {"stav": "caka", "preco": busy}
    try:
        st["kolo"] += 1
        uloz(st)
        zapis_kolo({"udalost": "start", "otazka": q, "kolo": st["kolo"], "zaklad": st["zaklad"], "hypoteza": h["id"],
                    "trieda": f"{cls_pl[0]}/forma{cls_pl[1]}", "pravidla": pp["odtlacok"]})
        sprava(f"kolo {st['kolo']} štart: základ {st['zaklad_id']}, trieda {cls_pl[0]}/forma{cls_pl[1]}, hypotéza {h['id']} "
               f"({h['popis']})", "bezi")
        zaklad, zi = st["zaklad"], st["zaklad_id"]
        # 1) trieda (patch 267: slabina, po vyčerpaní katalógu ďalšia trieda) a batéria základu s úlohami sudcu
        cls = tuple(cls_pl)
        bf = DIR / f"bateria-{zi}.json"
        d = json.loads(bf.read_text(encoding="utf-8")) if bf.exists() else None
        if d and all((r or {}).get("correct") for r in d["bateria"].values()):      # patch 263: párový test potrebuje úlohy
            bz, sudca = d["bateria"], set(d["sudca"])
        else:
            sudca = set()
            bz = ops["bateria"](zaklad, device, sudca)
            DIR.mkdir(parents=True, exist_ok=True)
            bf.write_text(json.dumps({"bateria": bz, "sudca": sorted(sudca)}, ensure_ascii=False), encoding="utf-8")
        # 2) materiál z jadra
        rd = Path(KMEN_RETAZE) if zaklad == KMEN else RECIPES / f"obnova-{zi}-retaze"
        if not (rd / "material.jsonl").exists():
            ops["zber_retazi"](zaklad, rd, device)
        mats = [str(rd)]
        if hlbka2_otvorena() and cls[0] == "d2":  # patch 276; patch 279: len pri triedach hĺbky 2 (Tvorca 16.12 18:16)
            rd2 = RECIPES / f"obnova-{zi}-retaze-d2"
            if not (rd2 / "material.jsonl").exists():
                n2 = ops["zber_retazi"](zaklad, rd2, device, PLAN_D2)
                zapis_kolo({"udalost": "material_retazi_d2", "zaklad": zaklad, "n": n2})
            if (rd2 / "material.jsonl").exists() and (rd2 / "material.jsonl").stat().st_size > 0:
                mats.append(str(rd2))
        if hlbka3_otvorena() and cls[0] == "d3":  # patch 287: vlastné reťaze hĺbky 3 len pri triedach hĺbky 3
            rd3 = RECIPES / f"obnova-{zi}-retaze-d3"
            if not (rd3 / "material.jsonl").exists():
                n3 = ops["zber_retazi"](zaklad, rd3, device, PLAN_D3)
                zapis_kolo({"udalost": "material_retazi_d3", "zaklad": zaklad, "n": n3})
            if (rd3 / "material.jsonl").exists() and (rd3 / "material.jsonl").stat().st_size > 0:
                mats.append(str(rd3))
        if h.get("chyby"):                       # patch 266: vlastné chyby slabej triedy opravené overovačom
            cd = RECIPES / f"obnova-{zi}-chyby-{cls[0]}f{cls[1]}"
            if not (cd / "material.jsonl").exists():
                ops["zber_chyb"](zaklad, cd, cls, device)
            n_ch = sum(1 for l in (cd / "material.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
            zapis_kolo({"udalost": "material_chyb", "otazka": q, "trieda": f"{cls[0]}/forma{cls[1]}", "n": n_ch})
            if n_ch == 0:
                raise RuntimeError("materiál chýb je prázdny - overovač neopravil žiadnu chybu slabej triedy")
            mats.append(str(cd))
        if h.get("vzor"):                        # patch 268: cielené vyhľadávanie podľa vzoru chýb
            vd = RECIPES / f"obnova-{zi}-vzor-{cls[0]}f{cls[1]}"
            if not (vd / "material.jsonl").exists():
                ops["zber_vzoru"](zaklad, vd, cls, device)
            sv = json.loads((vd / "stav.json").read_text(encoding="utf-8")) if (vd / "stav.json").exists() else {}
            n_v = sum(1 for l in (vd / "material.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
            zapis_kolo({"udalost": "material_vzoru", "otazka": q, "trieda": f"{cls[0]}/forma{cls[1]}", "n": n_v,
                        "vzory": sv.get("vzory"), "chybovost": sv.get("chybovost"), "povod": ZDROJ_VZORU})
            if n_v == 0:                         # bez významného vzoru: hypotéza je vyvrátená, nie technická chyba
                why = "žiadny významný vzor chýb" if not sv.get("vzory") else "pre vzor sa nenašla úloha s overenou reťazou"
                H._append(H.ROZ, {"otazka": q, "stav": "zavreta", "kto": "dohlad", "preco": f"H6: {why}", "kedy": H._now()})
                zapis_kolo({"udalost": "koniec", "otazka": q, "verdikt": "zlyhanie", "preco": why, "text": why,
                            "trieda": f"{cls[0]}/forma{cls[1]}", "cisla": {}})
                uloz(st)
                sprava(f"kolo {st['kolo']} {h['id']} ({cls[0]}/forma{cls[1]}): vyvrátené bez tréningu - {why}", "zlyhanie")
                return {"stav": "zlyhanie", "otazka": q, "preco": why}
            mats.append(str(vd))
        if h.get("skladac"):                     # patch 282: krátke reťaze zo skladača (overené zo zadania)
            sd = RECIPES / f"obnova-{zi}-skladac-{cls[0]}f{cls[1]}"
            if not (sd / "material.jsonl").exists():
                ops["zber_skladaca"](zaklad, sd, cls, device)
            n_s = sum(1 for l in (sd / "material.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
            zapis_kolo({"udalost": "material_skladaca", "otazka": q, "trieda": f"{cls[0]}/forma{cls[1]}", "n": n_s})
            if n_s == 0:
                raise RuntimeError("materiál skladača je prázdny")
            mats.append(str(sd))
        if h.get("qwen4"):                       # patch 281: materiál učiteľa Qwen4 zo zásobárne (pomoc učiteľa, oddelene)
            md = Path(h["material"])
            n_q = sum(1 for l in (md / "material.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()) \
                if (md / "material.jsonl").exists() else 0
            zapis_kolo({"udalost": "material_ucitela", "otazka": q, "trieda": f"{cls[0]}/forma{cls[1]}", "n": n_q,
                        "ucitel": UCITEL_Q4, "hypoteza": h["id"], "oblast": h.get("oblast"),
                        "pomoc": "učiteľ navrhol hypotézu a napísal riešenia, overovač ich prefiltroval - nie je to vlastná "
                                 "práca jadra"})
            if n_q == 0:
                raise RuntimeError(f"materiál učiteľa {h['id']} je prázdny")
            mats.append(str(md))
        h_tr = h
        if h.get("odmena"):                      # patch 286: úlohy pre učenie s odmenou (odmenu dá meranie mimo jadra)
            ud = RECIPES / f"obnova-{zi}-odmena-{cls[0]}f{cls[1]}"
            if not (ud / "ulohy.jsonl").exists():
                ops["zber_odmeny"](zaklad, ud, cls, device)
            n_o = sum(1 for l in (ud / "ulohy.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()) \
                if (ud / "ulohy.jsonl").exists() else 0
            zapis_kolo({"udalost": "material_odmeny", "otazka": q, "trieda": f"{cls[0]}/forma{cls[1]}", "n": n_o,
                        "odmena": "správne z myslenia 1, tip 0, zle -c/(1-c) (c = náhoda); výhoda v skupine 8 pokusov",
                        "pomoc": "pokusy píše jadro samo; odmenu dá meranie mimo jadra (lampy / výber možnosti), nie učiteľ"})
            if n_o == 0:
                raise RuntimeError("úlohy pre učenie s odmenou chýbajú")
            h_tr = {**h, "_ulohy": str(ud)}
        od = RECIPES / f"obnova-{zi}-opakovanie"
        if not (od / "material.jsonl").exists():
            druhy = sorted({m.split("/")[1] for m in bz if m.startswith("skills/")})
            ops["zber_opakovania"](zaklad, od, druhy, sudca, device)
        # 3) pre-commit, sady, lampa
        pr = pu["pravidlo"]
        pc = next((p for p in H.open_precommits().values() if p["otazka"] == q), None)
        if pc is None:
            pc, why = H.precommit_balik(
                q, h["zmena"], {h["zmena"]: "bez tréningu (základ)"}, {h["zmena"]: h["popis"]}, pu["odtlacok"],
                ocakava=f"{nazov_triedy(cls)}: aspoň {pr['uspech']['min_zmien']} zmien, viac ziskov ako strát, "
                        f"p < {pr['uspech']['alfa']}, na {n_hlavna(st, cls)} nových úlohách; "
                        f"hĺbka 0 nestratí viac ako {pr['kontrola']['max_strata']} z {N_MER}; "
                        f"batéria: {pravidlo_baterie_text(pp['pravidlo']['bateria'])}",
                vyvrati="ktorákoľvek z podmienok očakávania nesplnená",
                dovod_novy=f"cyklus obnovy (Tvorca 12.12 21:09-21:18), základ {zi}, slabina {nazov_triedy(cls)}, "
                           f"hypotéza {h['id']}" + (f" (hypotéza učiteľa {UCITEL_Q4}, pomoc učiteľa sa eviduje oddelene)"
                                                    if h.get("qwen4") else "")
                           + (f" | návrat {h['_navrat']} k nevyriešenej hypotéze s novými sadami ({VETA_NAVRAT})"
                              if h.get("_navrat") else "")
                           + (f" | učenie s odmenou ({VETA_ODMENA})" if h.get("odmena") else "") + znovu_otvorene(q),
                hypoteza=f"{zi}:{h['id']}" + (f":navrat{h['_navrat']}" if h.get("_navrat") else ""), kolo=st["kolo"],
                zaklad_cesta=zaklad)
            if pc is None:
                raise RuntimeError("pre-commit odmietnutý: " + "; ".join(why))
        seed = 870_000_000 + (int(H.fp([q, st["kolo"]]), 16) % 20_000) * 10_000
        hl, ko, vit = ops["sady"](n_hlavna(st, cls), cls, seed)     # patch 270: väčšia sada hlavnej triedy podľa predpisu
        ko = ko[:N_MER]
        val = validuj(vit) if validuj else _validuj(vit)
        H.register_set(f"{q}:validacia", vit)
        ok, why = H.pust(pc["id"], hl + ko, {x: val[x] for x in ("n", "kanarik", "paka")})
        if not ok:
            zapis_kolo({"udalost": "koniec", "otazka": q, "verdikt": "neplatne", "preco": "; ".join(why)})
            sprava(f"kolo {st['kolo']} {h['id']}: neplatné - {'; '.join(why)}", "neplatne")
            return {"stav": "neplatne", "preco": "; ".join(why)}
        # 4) tréning kópie
        brana = H.pust_170m()
        if brana:
            raise RuntimeError("brána 170M: " + "; ".join(brana))
        out = str(CHALLENGERS / f"NOVA8-170M-obnova-{zi}-{h['id']}-{pc['id']}.pt")
        if not ops["trening"](zaklad, out, mats + [str(od)], h_tr):
            raise RuntimeError("tréning nevytvoril kópiu")
        # 5) meranie: kópia proti základu (jadro samo) + batéria kópie
        pd2 = H.predpis_aktualny(HLBKA2)
        pair = lambda a, b: (sum(x == "0" and y == "1" for x, y in zip(a, b)), sum(x == "1" and y == "0" for x, y in zip(a, b)))
        bz_h, bk_h = ops["lampy"](zaklad, hl, device), ops["lampy"](out, hl, device)
        bz_k, bk_k = ops["lampy"](zaklad, ko, device), ops["lampy"](out, ko, device)
        uh, dh = pair(bz_h, bk_h)
        uk, dk = pair(bz_k, bk_k)
        bk = ops["bateria"](out, device, None)
        horsie = bateria_horsie(bz, bk, pp["pravidlo"]["bateria"])
        sh = [x for x in H._read(H.SADY) if x["beh"] == pc["id"]][-1]["sada"]
        mh = M.zapis(f"{q}:hlavna", sh, f"{cls[0]}/forma{cls[1]}", bk_h.count("1"), len(hl), up=uh, down=dh)
        mk = M.zapis(f"{q}:kontrola", sh, f"d0/forma{cls[1]}", bk_k.count("1"), len(ko), up=uk, down=dk)
        straz = None
        if cls[0] in ("d2", "d3") and pd2 is not None:   # patch 272: pri hĺbke 2 sa stráži hĺbka 1; patch 287: pri 3 hĺbka 2
            sz = pd2["pravidlo"]["straz_d1"]
            sc = "d1" if cls[0] == "d2" else "d2"
            k_s = int(sc[1])
            d1s = ops["sady"](int(sz["n"]), (sc, cls[1]), seed + 7_000_000)[0][:int(sz["n"])]
            H.register_set(f"{q}:straz-{sc}", d1s)
            bz_s, bk_s = ops["lampy"](zaklad, d1s, device), ops["lampy"](out, d1s, device)
            us, ds = pair(bz_s, bk_s)
            straz = [bz_s.count("1"), bk_s.count("1"), us, ds]
            M.zapis(f"{q}:straz-{sc}", sh, f"{sc}/forma{cls[1]}", bk_s.count("1"), len(d1s), up=us, down=ds)
            zle, pv = straz_poklesla(us, ds)
            if pv is not None:                      # patch 278: významný pokles, nie hrubé straty
                straz.append(pv)
                if zle:
                    horsie = horsie + [(f"stráž hĺbky {k_s} {sc}/forma{cls[1]}", -ds)]
            elif ds > int(sz["max_strata"]):
                horsie = horsie + [(f"stráž hĺbky {k_s} {sc}/forma{cls[1]}", -ds)]
        v = verdikt_vstup(M.vysledok(mh["id"], mk["id"], True), horsie, pr["kontrola"]["max_strata"])
        rr = H.close_run(pc["id"], q, sh, v)
        cisla = {"hlavna": [bz_h.count("1"), bk_h.count("1"), uh, dh, mh["p"]], "kontrola": [bz_k.count("1"), bk_k.count("1"), uk, dk],
                 "bateria_horsie": horsie, "lampa": [val["kanarik"], val["paka"]]}
        if straz is not None:
            cisla["straz_d1" if cls[0] == "d2" else "straz_d2"] = straz
        txt = text_verdiktu(rr, horsie, dk)
        zapis_kolo({"udalost": "koniec", "otazka": q, "verdikt": rr["verdikt"], "preco": rr["preco"], "text": txt,
                    "trieda": f"{cls[0]}/forma{cls[1]}", "cisla": cisla, "kopia": out})
        if rr["verdikt"] == "uspech":
            e = {"kopia": out, "otazka": q, "kolo": st["kolo"], "kedy": _now(), "predtym": zaklad, "trieda": list(cls),
                 "potvrdenie": None}
            st["prijate"].append(e)
            uloz(st)
            sprava(f"kolo {st['kolo']} {h['id']} ({cls[0]}/forma{cls[1]}): prešlo prvé meranie | hĺbka {cisla['hlavna']} d0 {cisla['kontrola']} - potvrdenie na druhej sade", "potvrdenie")
            return {"stav": rr["verdikt"], "otazka": q, "cisla": cisla, "potvrdenie": potvrdenie(st, e, ops, validuj, device, pu)}
        else:
            uloz(st)
            sprava(f"kolo {st['kolo']} {h['id']} ({cls[0]}/forma{cls[1]}): vyvrátené - {txt} | hlavná {cisla['hlavna']} "
                   f"d0 {cisla['kontrola']} | batéria horšie: {horsie}", "zlyhanie")
        return {"stav": rr["verdikt"], "otazka": q, "cisla": cisla}
    except Exception as e:                       # bez koncového zápisu: nabudúce jeden opakovací pokus, potom STOP
        sprava(f"kolo {st.get('kolo')} {h['id']}: pád {type(e).__name__}: {e}", "chyba")
        return {"stav": "pad", "preco": f"{type(e).__name__}: {e}"}
    finally:
        if hasattr(fh, "close"):
            fh.close()


DOKONCENE = ("uspech", "zlyhanie", "neplatne", "potvrdene", "neoverene", "skuska_hlbky2", "skuska_stupna")


def slucka(kolo_fn=None, max_kol: int = 1000) -> list[dict]:
    """Patch 264 (Tvorca 12.12 22:10 „potrebujeme server čo najviac využívať. Platí sa za čas, nie výkon.“): ďalšie kolo
    hneď po dokončenom, bez čakania na cron a bez medzery, v ktorej by kartu zobral iný beh. Končí, keď kolo nedobehne
    do verdiktu (čaká na kartu, pád, STOP, vyčerpaný katalóg, zavretá trening-170m) - cron to skúsi znova o 5 min."""
    kolo_fn = kolo_fn or kolo
    out = []
    for _ in range(max_kol):
        r = kolo_fn()
        out.append(r)
        if r.get("stav") not in DOKONCENE:
            break
    return out


def _novy_proces() -> None:
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, "-m", "evo.engine.obnova", "--slucka"])


def beh_slucky(kolo_fn=None, exec_fn=None) -> list[dict]:
    """Patch 273: jedno kolo na proces. 13.12 20:05 kolo 12 spadlo na CUDA OOM - proces slučky bežal od 07:25 cez šesť
    kôl a pamäť karty v ňom zostávala obsadená. Po dokončenom kole sa slučka nahradí novým procesom (os.execv, ten istý
    PID, zámok cronu ostáva), takže každé kolo začína s čistou pamäťou a s aktuálnym kódom. Bez medzery na karte."""
    rs = slucka(kolo_fn, max_kol=1)
    if rs and rs[-1].get("stav") in DOKONCENE and not STOP.exists():
        for r in rs:
            print(json.dumps(r, ensure_ascii=False, default=str), flush=True)
        (exec_fn or _novy_proces)()
        return []
    return rs


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kolo", action="store_true")
    ap.add_argument("--slucka", action="store_true", help="patch 264: kolá za sebou bez prestávky, kým cyklus beží")
    ap.add_argument("--stav", action="store_true")
    a = ap.parse_args(argv)
    if a.kolo:
        print(json.dumps(kolo(), ensure_ascii=False, default=str), flush=True)
    if a.slucka:
        for r in beh_slucky():
            print(json.dumps(r, ensure_ascii=False, default=str), flush=True)
    if a.stav:
        st = stav()
        print(json.dumps({**st, "dalsia": (dalsia_hypoteza(st) or {}).get("id"), "kola": kola()[-5:]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
