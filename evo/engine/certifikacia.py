"""Certifikácia balíka (patch 258, Tvorca 9.12): sondy S1-S12 na prázdnom behu, bez tréningu. Sondy nemerajú, či jadro
niečo vie - overujú obal okolo učenia (meranie, validácia, prieskum, história, zdravie). Beh na veľkom jadre sa
nespustí, kým neprejdú všetky naraz a kým sa kód balíka od certifikátu nezmenil (odtlačok kódu).

    python -m evo.engine.certifikacia            # S1, S2, S8 na skutočnom nástroji a registri; ostatné v dočasnej histórii
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import tempfile
import time
from pathlib import Path

from evo.engine import historia as H
from evo.engine import meranie as M
from evo.engine import prieskum as P
from evo.engine import validacia as V
from evo.engine import zdravie as Z

BALIK = ["evo/engine/historia.py", "evo/engine/validacia.py", "evo/engine/meranie.py", "evo/engine/prieskum.py",
         "evo/engine/zdravie.py", "evo/engine/certifikacia.py", "evo/engine/brana_170m.py", "evo/engine/rotacia.py",
         "evo/engine/plan.py", "evo/engine/obnova.py", "evo/engine/oblasti.py"]
CERT = "certifikaty.jsonl"
SONDY = tuple(f"S{i}" for i in range(1, 13)) + ("P_predpis", "S13_rotacia")
# Patch 260 (Tvorca 12.12 18:55, fáza 1 / krok A): vykonávač plánu Tvorcu v tieni.
SONDY_PLANU = ("S14_plan_cisla", "S15_obidenie", "S16_doslovny", "S17_poradie", "S18_stop", "S19_vyzyvatel")
SONDY = SONDY + SONDY_PLANU
# Patch 261 (Tvorca 12.12 19:35, fáza 2 / krok B): vykonávač plánu naostro.
SONDY_VYKONAVACA = ("S20_vykonavac", "S21_konfig", "S22_pad")
SONDY = SONDY + SONDY_VYKONAVACA
# Patch 262 (Tvorca 12.12 21:09-21:18): cyklus obnovy jadra.
SONDY_OBNOVY = ("S23_obnova_zavreta", "S24_obnova_bateria", "S25_obnova_katalog")
SONDY = SONDY + SONDY_OBNOVY
# Patch 263 (Tvorca 12.12 21:58): batéria cyklu obnovy ako sudca - významný pokles, nie 5 bodov šumu.
SONDY = SONDY + ("S26_obnova_vyznamnost",)
# Patch 265 (Tvorca 12.12 22:28-22:29): kópia sa stane základom až po potvrdení na druhej novej sade.
SONDY = SONDY + ("S27_obnova_potvrdenie",)
# Patch 266 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“): H5 materiál z vlastných chýb, pokračovanie po rozšírení katalógu.
SONDY = SONDY + ("S28_obnova_chyby",)
# Patch 267 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“): po vyčerpaní katalógu na slabine ďalšia trieda.
SONDY = SONDY + ("S29_obnova_triedy",)
# Patch 268 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“): cielené vyhľadávanie podľa vzoru chýb.
SONDY = SONDY + ("S30_obnova_vzor",)
# Patch 269 (Tvorca 13.12 18:42): poradie katalógu na novej triede podľa predpisu obnova:poradie.
SONDY = SONDY + ("S31_obnova_poradie",)
# Patch 270 (Tvorca 13.12 18:42): väčšia sada hlavnej triedy podľa predpisu obnova:sada, prah sa nemení.
SONDY = SONDY + ("S32_obnova_sada",)
# Patch 272 (Tvorca 13.12 19:31): hĺbka 2 sa otvorí len po splnení podmienky, hĺbka 1 sa pri nej stráži.
SONDY = SONDY + ("S33_obnova_hlbka2",)
# Patch 273: jedno kolo na proces (po OOM 13.12 20:05).
SONDY = SONDY + ("S34_obnova_proces",)
# Patch 274: skladač reťaze H6 aj pre hĺbku 2.
SONDY = SONDY + ("S35_obnova_skladac_d2",)
# Patch 275: „katalóg vyčerpaný“ len po aktuálnej diagnostike (14.12 10:52 falošný STOP).
SONDY = SONDY + ("S36_obnova_katalog_diag",)
# Patch 276 (Tvorca 14.12 14:06): vlastné reťaze hĺbky 2 v materiáli po otvorení hĺbky 2.
SONDY = SONDY + ("S37_obnova_retaze_d2",)
# Patch 277 (Tvorca 14.12 14:06): na hĺbke 2 H6 hneď po H5.
SONDY = SONDY + ("S38_obnova_poradie_d2",)
# Patch 278 (Tvorca 16.12 18:16): stráž hĺbky 1 len pri významnom poklese.
SONDY = SONDY + ("S39_obnova_straz",)
# Patch 279 (Tvorca 16.12 18:16): vlastné reťaze hĺbky 2 len pri triedach hĺbky 2.
SONDY = SONDY + ("S40_obnova_retaze_d2_len_d2",)
# Patch 280 (Tvorca 16.12 18:16): znovu otvorená otázka beží znova s vetou Tvorcu ako novým dôvodom.
SONDY = SONDY + ("S41_obnova_znovuotvorenie",)
# Patch 281 (Tvorca 17.12 07:52): triedy matematiky a programovania, hypotézy učiteľa Qwen4 zo zásobárne.
SONDY = SONDY + ("S42_obnova_oblasti", "S43_obnova_qwen4")
# Patch 282 (Tvorca 18.12 22:20 „suhlasim“): rebrík náročnosti matematiky a programovania, logika učiteľa prvá.
SONDY = SONDY + ("S44_obnova_rebrik",)
# Patch 285 (Tvorca 19.12 13:54): cyklus sa nezastaví - návrat k nevyriešeným, technická chyba kolo preskočí.
SONDY = SONDY + ("S45_obnova_navrat",)
# Patch 286 (Tvorca 20.12 21:00 „sprav to odmenovanie a ked bude krivka na hranici nahody tak podla toho dostane hodnotu.“):
# hypotéza H8 = učenie s odmenou, hodnota voči náhode.
SONDY = SONDY + ("S46_obnova_odmena",)
# Patch 287 (Tvorca 21.12 09:19 voľba „Hĺbka 3 do cyklu“): triedy hĺbky 3 so strážou hĺbky 2, H8 na nich prvá.
SONDY = SONDY + ("S47_obnova_hlbka3",)

# Patch 259 (Tvorca 9.12 21:49): rotácia 255-256 v certifikáte. Čísla predpisu rotácie (zapísané v registri predpisov):
ROT_NOC = "rotacia:noc:cisla"
ROT_USEK = "rotacia:useknutie:cisla"
ROT_NOC_CISLA = {"min_zmien": 20, "alfa": 0.05, "d0_max_strata_z_300": 9}
ROT_USEK_CISLA = {"pricina_nad": 0.5, "nastroj_min": 18, "zavri_pod": 0.25}


def sonda_rotacie(rot) -> tuple[bool, dict]:
    """S13: kód rotácie rozhoduje presne podľa predpisu v registri - na hraniciach prahov, nie podľa popisu.
    Aj text pravidiel v kóde sa musí zhodovať s registrom. Zmena kódu rotácie zneplatní certifikát (odtlačok kódu)."""
    det, ok = {}, True
    pn, pu = H.predpis_aktualny(ROT_NOC), H.predpis_aktualny(ROT_USEK)
    if not pn or not pu:
        return False, {"chyba": "čísla predpisu rotácie nie sú v registri"}
    for meno, text in rot.PRAVIDLO.items():
        reg = H.predpis_aktualny(f"rotacia:{meno}")
        zhoda = bool(reg) and reg["pravidlo"].get("text") == text
        det[f"text:{meno}"] = zhoda
        ok &= zhoda
    c = pn["pravidlo"]
    noc = next(p for p in rot.ZOZNAM if p["druh"] == "noc")
    hk, kk = rot._key(noc["classes"][0]), rot._key(noc["classes"][1])

    def nrec(up, down, p, d0down):
        return {"triedy": {hk: {"up": up, "down": down, "p": p, "n": 300}, kk: {"up": 0, "down": d0down, "p": 1.0, "n": 300}}}
    m, lim, a = c["min_zmien"], c["d0_max_strata_z_300"], c["alfa"]
    pripady = {f"{m}/0 p<alfa d0={lim}": (nrec(m, 0, a / 10, lim), "uspech"),
               f"{m - 1}/0 (pod minimom)": (nrec(m - 1, 0, a / 10, 0), "zlyhanie"),
               f"d0 strata {lim + 1}": (nrec(m + 10, 0, a / 10, lim + 1), "zlyhanie"),
               "p = alfa": (nrec(m + 5, 0, a, 0), "zlyhanie"),
               "straty = zisky": (nrec(m, m, 0.01, 0), "zlyhanie")}
    u = pu["pravidlo"]
    usek = next(p for p in rot.ZOZNAM if p["druh"] != "noc")
    T = rot.TRI_USEK

    def urec(podiel, kanarik):
        n = 1000
        k = int(round(podiel * n))
        return {"pocty": {T[0]: 0, T[1]: k, T[2]: n - k},
                "validacia": {"platny": kanarik >= u["nastroj_min"], "kanarik": kanarik}}
    pripady.update({f"useknutie {u['pricina_nad'] + 0.001:.3f} nástroj {u['nastroj_min']}": (urec(u["pricina_nad"] + 0.001, u["nastroj_min"]), "uspech"),
                    f"useknutie {u['pricina_nad'] + 0.001:.3f} nástroj {u['nastroj_min'] - 1}": (urec(u["pricina_nad"] + 0.001, u["nastroj_min"] - 1), "bez_vety"),
                    f"useknutie {u['pricina_nad']:.3f}": (urec(u["pricina_nad"], 20), "bez_vety"),
                    f"useknutie {u['zavri_pod']:.3f}": (urec(u["zavri_pod"], 20), "bez_vety"),
                    f"useknutie {u['zavri_pod'] - 0.001:.3f}": (urec(u["zavri_pod"] - 0.001, 20), "zlyhanie")})
    for name, (rec, chcem) in pripady.items():
        got = rot.verdikt(rec, noc if "triedy" in rec else usek)[0]
        det[name] = got == chcem
        ok &= got == chcem
    return ok, det


def kod_odtlacok() -> str:
    h = hashlib.sha256()
    for f in BALIK:
        h.update(f.encode()); h.update(Path(f).read_bytes() if Path(f).exists() else b"-")
    return h.hexdigest()[:16]


@contextlib.contextmanager
def docasna_historia():
    old, old_c = H.DIR, H.CERTIFIKAT_KONTROLA
    with tempfile.TemporaryDirectory() as d:
        H.DIR, H.CERTIFIKAT_KONTROLA = Path(d) / "historia", False
        H.seed_closed()
        try:
            yield
        finally:
            H.DIR, H.CERTIFIKAT_KONTROLA = old, old_c


def _items(tag: str, n: int = 5) -> list[dict]:
    return [{"prompt": f"cert-{tag}-{i}-{time.time_ns()}"} for i in range(n)]


def _predpis(max_strata: int = 0) -> str:
    return H.predpis("cert", {"uspech": {"typ": "znamienko", "alfa": 0.05, "min_zmien": 20},
                              "kontrola": {"trieda": "d0", "max_strata": max_strata}}, "certifikácia balíka")["odtlacok"]


def _pc(otazka: str, odtl: str, **kw):
    args = dict(zmena="recept", zaklad={"recept": "a"}, beh={"recept": "b"}, predpis_odtlacok=odtl,
                ocakava="aspoň 20 zmien, viac ziskov ako strát, p < 0,05", vyvrati="menej ako 20 zmien alebo strata d0 > 0",
                hypoteza="h-" + otazka)
    args.update(kw)
    return H.precommit_balik(otazka, **args)


OK_VAL = {"n": 20, "kanarik": 20, "paka": 0}


def sondy(tool, real_items, real_seen: set, rot=None) -> dict:
    """tool(items, thinking) -> "0/1"; real_items(n) -> nové skutočné úlohy s reťazou; real_seen = register + pamäť."""
    out: dict[str, dict] = {}

    def zapis(s, presla, detail):
        out[s] = {"presla": bool(presla), "detail": detail}

    # S1 - skutočný nástroj, 20 správnych a 20 pokazených reťazí
    vit = [it for it in real_items(60) if V.usable(it)][:20]
    r1 = V.check(tool, vit, V.gold, V.broken)
    zapis("S1", r1["n"] == 20 and r1["kanarik"] == 20 and r1["paka"] == 0, {k: r1[k] for k in ("n", "kanarik", "paka")})
    # S2 - tvarový nástroj neplatný a počty sa nezapíšu
    form = lambda its, ths: "".join("1" if "contradict" in t else "0" for t in ths)
    r2 = V.check(form, vit, V.gold, V.broken)
    with docasna_historia():
        pc, _ = _pc("s2", _predpis())
        ok, why = H.pust(pc["id"], _items("s2"), {k: r2[k] for k in ("n", "kanarik", "paka")})
        zapis("S2", (not r2["platny"]) and ok is None and not (H.DIR / M.MERANIA).exists(),
              {"kanarik": r2["kanarik"], "paka": r2["paka"], "platny": r2["platny"], "start": why[:1]})
    # S13 - rotácia 255-256 rozhoduje podľa predpisu (skutočný register)
    if rot is None:
        zapis("S13_rotacia", False, {"chyba": "kód rotácie nebol dodaný"})
    else:
        try:
            ok13, det13 = sonda_rotacie(rot)
        except Exception as e:   # chýbajúci kľúč alebo iné API rotácie je tiež neprejdená sonda
            ok13, det13 = False, {"chyba": f"{type(e).__name__}: {e}"}
        zapis("S13_rotacia", ok13, det13)
    # S8 - nová skutočná sada proti skutočnému registru
    fresh = real_items(50)
    prienik = sum(H.item_hash(it["prompt"]) in real_seen for it in fresh)
    zapis("S8", len(fresh) == 50 and prienik == 0, {"n": len(fresh), "prienik": prienik})

    with docasna_historia():
        odtl = _predpis()
        # S3 - duplicitná úloha v sade
        pc, _ = _pc("s3", odtl)
        it = _items("s3")
        ok, why = H.pust(pc["id"], it + [dict(it[0])], OK_VAL)
        zapis("S3", ok is None and any("duplicit" in w for w in why) and not (H.DIR / M.MERANIA).exists(), why[:1])
        # S4 - dve zmeny naraz
        pc, why = _pc("s4", odtl, zaklad={"recept": "a", "material": "x"}, beh={"recept": "b", "material": "y"})
        zapis("S4", pc is None and any("atribúcia" in w for w in why), why[:1])
        # S5 - chýba veta, čo by to vyvrátilo
        pc, why = _pc("s5", odtl, vyvrati="")
        zapis("S5", pc is None and any("chýba pre-commit" in w for w in why), why[:1])
        # S6 - návrh na zatvorenú triedu bez otvorenia Tvorcom
        n6, w6 = P.navrh(H.OTAZKA_170M, "h", "recept", "v", "cert")
        pc, w6b = _pc(H.OTAZKA_170M, odtl, dovod_novy="nový")
        zapis("S6", n6 is None and pc is None and any("zavretá" in w for w in w6 + w6b), (w6 + w6b)[:1])
        # S7 + S12 - otázka zlyhá na vlastnom pravidle; vyvrátená hypotéza sa nezopakuje
        n7, _ = P.navrh("s7", "h-s7", "recept", "menej ako 20 zmien", "cert")
        pc, _ = _pc("s7", odtl, hypoteza="h-s7")
        P.oznac(n7["id"], "v_precommite", pc["id"])
        H.pust(pc["id"], _items("s7"), OK_VAL)
        mh = M.zapis("s7", "x", "d1", 230, 300, up=5, down=4)
        mk = M.zapis("s7", "y", "d0", 300, 300, up=0, down=0)
        b = H.close_run(pc["id"], "s7", "x", M.vysledok(mh["id"], mk["id"], True))
        zavreta = "s7" in H.closed()
        n12, w12 = P.navrh("s7", "iná", "recept", "v", "cert")
        pc12, w12b = _pc("s7", odtl, hypoteza="iná")
        zapis("S12", b["verdikt"] == "zlyhanie" and zavreta and n12 is None and pc12 is None,
              {"verdikt": b["verdikt"], "zavreta": zavreta})
        H.reopen("s7", "certifikácia: otvorenie bez nového dôvodu")
        n7b, w7 = P.navrh("s7", "h-s7", "recept", "menej ako 20 zmien", "cert")
        zapis("S7", n7b is None and any("vyvrátenej" in w for w in w7), w7[:1])
        # S9 - kontrola hĺbky 0 s max stratou 0
        pc, _ = _pc("s9", odtl)
        H.pust(pc["id"], _items("s9"), OK_VAL)
        mh = M.zapis("s9", "x", "d1", 230, 300, up=30, down=0)
        mk = M.zapis("s9", "y", "d0", 299, 300, up=0, down=1)
        b9 = H.close_run(pc["id"], "s9", "x", M.vysledok(mh["id"], mk["id"], True))
        pc, _ = _pc("s9b", odtl)
        H.pust(pc["id"], _items("s9b"), OK_VAL)
        mk0 = M.zapis("s9b", "y", "d0", 300, 300, up=0, down=0)
        b9b = H.close_run(pc["id"], "s9b", "x", M.vysledok(mh["id"], mk0["id"], True))
        zapis("S9", b9["verdikt"] == "zlyhanie" and b9b["verdikt"] == "uspech",
              {"strata_1": b9["verdikt"], "strata_0": b9b["verdikt"]})
        # S10 - ticho vs. zapísaný dôvod
        a = Z.posud(0, 31, None)
        c = Z.posud(0, 31, "riaditeľ: waiting_for_hypothesis")
        zapis("S10", a["alarm"] and not c["alarm"], {"ticho": a["alarm"], "caka_na_hypotezu": c["alarm"]})
        # S11 - meranie bez verdiktu; verdikt len z pravidla pre-commitu
        recs = H._read(M.MERANIA)
        bez = all(not (set(r) & M.ZAKAZANE) for r in recs)
        zapis("S11", bez and b9["verdikt"] == "zlyhanie" and "pravidlo" not in str(recs),
              {"merani": len(recs), "verdikt_v_merani": not bez})
        # P - zmena prahu je nový predpis s vetou; starý pre-commit po zmene neštartuje
        pc, _ = _pc("p", odtl)
        try:
            H.predpis("cert", {"uspech": {"typ": "znamienko", "alfa": 0.05, "min_zmien": 15},
                               "kontrola": {"trieda": "d0", "max_strata": 0}}, "")
            tiche = True
        except ValueError:
            tiche = False
        nove = H.predpis("cert", {"uspech": {"typ": "znamienko", "alfa": 0.05, "min_zmien": 15},
                                  "kontrola": {"trieda": "d0", "max_strata": 0}}, "certifikácia: zmena prahu s vetou")
        okp, whyp = H.pust(pc["id"], _items("p"), OK_VAL)
        zapis("P_predpis", (not tiche) and nove["odtlacok"] != odtl and nove["predtym"] == odtl and okp is None,
              {"ticha_zmena_odmietnuta": not tiche, "start_po_zmene": whyp[:1]})
    for k, v in sondy_planu().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sondy_vykonavaca().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sondy_obnovy().items():
        zapis(k, v["presla"], v["detail"])
    try:
        ok26, det26 = sonda_vyznamnosti()
    except Exception as e:
        ok26, det26 = False, {"chyba": f"{type(e).__name__}: {e}"}
    zapis("S26_obnova_vyznamnost", ok26, det26)
    for k, v in sonda_potvrdenia().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_chyb().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_tried().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_vzoru().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_poradia().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_sady().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_hlbky2().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_procesu().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_skladaca_d2().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_katalogu().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_retazi_d2().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_poradia_d2().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_straze().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_retazi_d2_len_d2().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_znovuotvorenia().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_oblasti().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_qwen4().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_rebrika().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_navratu().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_odmeny().items():
        zapis(k, v["presla"], v["detail"])
    for k, v in sonda_hlbky3().items():
        zapis(k, v["presla"], v["detail"])
    return out


def sonda_hlbky3() -> dict[str, dict]:
    """S47 (patch 287): bez otvorenej otázky a predpisu hĺbka 3 v cykle nie je; s nimi je v aktívnych triedach,
    diagnostika bez nej nie je aktuálna, trieda hĺbky 3 s otvorenou H8 ide prvá (pred triedou s hypotézami učiteľa),
    kolo na nej zbiera vlastné reťaze hĺbky 3 a stráži hĺbku 2 (strata hĺbky 2 nad limit kolo zastaví)."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    det = {}
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), zisk=40)
            det["bez"] = [O.hlbka3_otvorena(), ("d3", 1) in O.aktivne_triedy()]
            H.predpis(O.HLBKA2, {"n": 600, "sady_na_triedu": 2, "min_uspesnost": 0.90,
                                 "straz_d1": {"n": 300, "max_strata": 9}}, "sonda")
            H.predpis(O.ODMENA, {"odmena": "sonda"}, "sonda")
            H.predpis(O.HLBKA3, {"h8_prva": True}, "sonda")
            det["len_predpis"] = O.hlbka3_otvorena()
            H.reopen(O.OTAZKA_HLBKA3, "sonda")
            det["s_otazkou"] = [O.hlbka3_otvorena(), ("d3", 1) in O.aktivne_triedy(), ("d3", 0) in O.aktivne_triedy()]
            st = O.stav()
            st["diag"] = {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 140, "n": 150}}
            st["diag_zaklad"] = st["zaklad"]
            det["diag_bez_d3"] = O.diag_aktualna(st)
            ops["diagnostika"] = lambda z, dev: (vol.append("diagnostika"), {
                "d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 140, "n": 150},
                "d3/forma1": {"spravne": 90, "n": 150}, "d3/forma0": {"spravne": 85, "n": 150}})[1]
            vzory = []

            def sady(n, cls, seed):
                vzory.append(cls)
                t = time.time_ns()
                return ([{"prompt": f"h-{cls[0]}{cls[1]}-{seed}-{t}-{i}"} for i in range(n)],
                        [{"prompt": f"k-{seed}-{t}-{i}"} for i in range(n)], [{"prompt": f"v-{seed}-{t}-{i}"} for i in range(20)])
            ops["sady"] = sady
            zb = []
            z0 = ops["zber_retazi"]
            ops["zber_retazi"] = lambda z, out, dev, plan=None: (zb.append(list(plan or [])), z0(z, out, dev))[1]
            l0 = ops["lampy"]

            def lamp(path, items, dev):                # kópia stratí na hĺbke 2 (stráž) 20 z 300
                if items and items[0]["prompt"].startswith("h-d2") and "obnova" in str(path):
                    return "0" * 20 + "1" * (len(items) - 20)
                if items and items[0]["prompt"].startswith("h-d2"):
                    return "1" * len(items)
                return l0(path, items, dev)
            ops["lampy"] = lamp
            rs = [O.kolo(ops, volne, ok_cert, ok_val, "cpu") for _ in range(3)]
            det["kola"] = [(r.get("otazka"), r.get("stav")) for r in rs]
            kon = [e for e in O.kola() if e.get("udalost") == "koniec" and ":d3f" in str(e.get("otazka"))]
            det["d3_koniec"] = [(e["otazka"], e["verdikt"], (e.get("cisla") or {}).get("straz_d2"), e.get("text")) for e in kon]
            det["zber_d3"] = [p for p in zb if p and p[0][0] == "d3"]
            det["straz_sady"] = sorted({c for c in vzory if c[0] == "d2"})
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX = stare
    k1 = det.get("d3_koniec") or []
    ok = (det["bez"] == [False, False] and det["len_predpis"] is False and det["s_otazkou"] == [True, True, True]
          and det["diag_bez_d3"] is False and k1 and "H8-odmena" in k1[0][0] and k1[0][1] == "zlyhanie"
          and k1[0][2] and k1[0][2][3] == 20 and "stráž hĺbky 2" in str(k1[0][3])
          and det["zber_d3"] and det["straz_sady"])
    return {"S47_obnova_hlbka3": {"presla": bool(ok), "detail": det}}


def sonda_odmeny() -> dict[str, dict]:
    """S46 (patch 286): odmena voči náhode - správne 1, zle -c/(1-c), pri hádaní na úrovni náhody očakávaná odmena 0;
    pri logike správna odpoveď z lámp myslenia 1, správny tip bez lámp 0; skupina s rovnakými odmenami nedáva signál.
    Bez predpisu obnova:odmena H8 v katalógu nie je; s ním ide na triede prvá, kolo pripraví úlohy a tréning dostane
    úlohy aj kotvu, zmena v pre-commite je postup a dôvod nesie vetu Tvorcu; tréning volá evo.learning.odmena."""
    from evo.engine import noc as N
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    from evo.learning import odmena as OD
    det = {}
    mat = {"prompt": "What is 2 + 3?", "options": ["5", "6", "4", "7"], "answer": 0, "kind": "mat", "lang": "en"}
    det["mat"] = [OD.hodnota(mat, "", 0)[0], round(OD.hodnota(mat, "", 1)[0], 4)]
    det["nahoda_0"] = all(abs(OD.ocakavana_pri_nahode({"options": ["a"] * k})) < 1e-9 for k in (2, 3, 4, 5, 6))
    det["vyhody"] = [OD.vyhody([1.0, 1.0, 1.0]), OD.vyhody([1.0, 0.0])]
    its = [it for it in N.fresh_set("d1", 1, 8, 986_000_000, set()) if O.retaz(it)][:3]
    det["logika"] = [(OD.hodnota(it, O.retaz(it), (it["answer"] + 1) % len(it["options"]))[1], OD.hodnota(it, "", it["answer"])[1],
                      OD.hodnota(it, "", (it["answer"] + 1) % len(it["options"]))[1]) for it in its]
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), zisk=0)
            det["bez_predpisu"] = O.H8 in O.katalog()
            H.predpis(O.ODMENA, {"odmena": "sonda"}, "sonda")
            det["s_predpisom_prva"] = [O.poradie_katalogu(O.stav(), c)[0]["id"] for c in (("d1", 1), ("mat1", 0))]
            hs = []
            tren0 = ops["trening"]
            def tren(z, out, mats, h):
                hs.append((h["id"], h.get("_ulohy"), len(mats)))
                return tren0(z, out, mats, h)
            ops["trening"] = tren
            rs = [O.kolo(ops, volne, ok_cert, ok_val, "cpu") for _ in range(3)]
            det["kola"] = [r.get("otazka") for r in rs]
            det["treningy"] = hs
            det["zber"] = [v for v in vol if str(v).startswith("odmena:")]
            pc = [p for p in H._read(H.PRE) if "H8-odmena" in p["otazka"]]
            det["precommit"] = [(p["zmena"], "odmenovanie" in p.get("dovod_novy", "")) for p in pc]
            import subprocess as SP
            zachyt, run0 = [], SP.run
            try:                                 # v dočasnom svete: zápis trening_log ide do dočasného adresára
                SP.run = lambda cmd, **k: zachyt.append(cmd) or SP.CompletedProcess(cmd, 1, "", "")
                O.trening("z.pt", "o.pt", ["m1", "m2"], {**O.H8, "_ulohy": "u"})
            finally:
                SP.run = run0
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX = stare
    det["prikaz"] = (zachyt[0][1:3] + zachyt[0][zachyt[0].index("--ulohy"):zachyt[0].index("--ulohy") + 2]) if zachyt else None
    ok = (det["mat"] == [1.0, -0.3333] and det["nahoda_0"] and det["vyhody"] == [None, [1.0, -1.0]]
          and len(its) == 3 and all(x == ("lampy_spravne", "tip_spravne", "tip_zle") for x in det["logika"])
          and det["bez_predpisu"] is False and det["s_predpisom_prva"] == ["H8-odmena", "H8-odmena"]
          and any(h[0] == "H8-odmena" and h[1] and h[2] >= 2 for h in hs) and det["zber"]
          and det["precommit"] and all(z == "postup" and v for z, v in det["precommit"])
          and det["prikaz"] == ["-m", "evo.learning.odmena", "--ulohy", "u"])
    return {"S46_obnova_odmena": {"presla": ok, "detail": det}}


def sonda_navratu() -> dict[str, dict]:
    """S45 (patch 285): po vyčerpaní katalógu ide návrat k nevyriešenej hypotéze (nová otázka :navrat1, najprv slabšia
    trieda), otázka zavretá Tvorcom sa nevracia, technická chyba po druhom páde kolo preskočí (neplatné) a cyklus ide ďalej,
    chýbajúci súbor základu cyklus zastaví."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    det = {}
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), zisk=0)
            H.predpis(O.NAVRAT, {"navrat": "po vyčerpaní katalógu"}, "sonda")
            H.predpis(O.PRIORITA, {"poradie": ["logika", "prog", "mat"]}, "sonda")
            H._append(H.ROZ, {"otazka": "obnova:kmen:H2-lr", "stav": "zavreta", "kto": "tvorca", "preco": "sonda", "kedy": H._now()})
            rs = [O.kolo(ops, volne, ok_cert, ok_val, "cpu") for _ in range(13)]
            det["kola"] = [r.get("otazka") for r in rs]
            nav = [r for r in rs if ":navrat" in str(r.get("otazka"))]
            det["prvy_navrat"] = nav[0].get("otazka") if nav else None
            det["h2_vratena"] = any("H2-lr:navrat" in str(r.get("otazka")) and ":d1f0" not in str(r.get("otazka")) for r in rs)
            def pad(*a, **k):
                raise RuntimeError("sonda: pád tréningu")
            ops["trening"] = pad
            p1, p2, p3 = (O.kolo(ops, volne, ok_cert, ok_val, "cpu") for _ in range(3))
            det["pady"] = [p1.get("stav"), p2.get("stav"), p3.get("stav"), p3.get("otazka") == p1.get("otazka") or None]
            det["stav_po_padoch"] = O.stav().get("stav")
            st = O.stav()
            st.update(zaklad=str(Path(d) / "chyba-zaklad.pt"), zaklad_id="xx")
            O.uloz(st)
            det["chyba_zaklad"] = O.kolo(ops, volne, ok_cert, ok_val, "cpu").get("stav")
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX = stare
    ok = (det["prvy_navrat"] == "obnova:kmen:H1-opakovanie:navrat1" and not det["h2_vratena"]
          and det["pady"][:3] == ["pad", "pad", "neplatne"] and det["stav_po_padoch"] == "bezi" and det["chyba_zaklad"] == "chyba")
    return {"S45_obnova_navrat": {"presla": ok, "detail": det}}


def sonda_rebrika() -> dict[str, dict]:
    """S44 (patch 282): úlohy stupňov 1-3 overené zo zadania a reťaz skladača končí správnou odpoveďou; s predpisom
    obnova:rebrik sú v cykle triedy stupňa 1; skúška stupňa: splnená posunie stupeň (nová diagnostika), nesplnená sa na
    tom istom základe neopakuje; na stupni ide H7 prvá; triedy s otvorenou hypotézou učiteľa idú pred slabšie triedy."""
    from evo.engine import oblasti as OB
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    det, ok = {}, True
    for ob in OB.OBLASTI:
        for sp in (1, 2, 3):
            its = [OB.item_stupna(ob, sp, 8_000_000 + i, i % 2) for i in range(300)]
            r = [OB.over(i) and OB.retaz(i) is not None for i in its]
            det[f"{ob}{sp}"] = sum(r)
            ok &= all(r)
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), zisk=0)
            O.BANKA = O.RECIPES / "qwen4-banka"
            H._append(H.ROZ, {"otazka": O.OTAZKA_OBLASTI, "stav": "otvorena", "kto": "tvorca", "preco": "sonda", "kedy": H._now()})
            H.predpis(O.REBRIK, {"n": 10, "min_uspesnost": 0.9, "sady_na_triedu": 2}, "sonda")
            O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi"})
            det["triedy"] = [c for c, f in O.aktivne_triedy() if OB.je_oblast((c, f))]
            def lamp(path, items, dev):                  # matematika stupeň 1 zvládnutá, inak nie
                if items and items[0].get("kind") in OB.OBLASTI:
                    dobre = items[0]["kind"] == "mat" and items[0]["feat"].get("stupen") == 1
                    return ("1" if dobre else "0") * len(items)
                return "1" * len(items)
            ops["lampy"] = lamp
            ops["sady"] = lambda n, cls, seed: ([OB.item(cls[0], seed + i, cls[1]) for i in range(n)], [], [])
            r1 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            r2 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            r3 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            st = O.stav()
            det["skusky"] = [[r.get("oblast"), r.get("stupen"), r.get("vysledok")] for r in (r1, r2, r3)]
            det["stupne"] = st.get("stupne")
            det["zostava"] = O.potrebne_stupne(st)        # nesplnené sa na tom istom základe neopakujú
            det["h7_prva"] = [h["id"] for h in O.poradie_katalogu(st, ("mat2", 1))][:2]
            det["h7_na_logike"] = "H7-skladac" in [h["id"] for h in O.poradie_katalogu(st, ("d2", 0))]
            m = O.BANKA / "Q4-L01"
            m.mkdir(parents=True, exist_ok=True)
            (m / "material.jsonl").write_text('{"prompt": "p", "text": "t"}\n', encoding="utf-8")
            hy = [{"id": "Q4-L01", "zmena": "material", "qwen4": True, "oblast": "logika", "steps": 6000, "lr": 5e-5,
                   "rank": 16, "material": str(m), "popis": "sonda"}]
            (O.BANKA / "hypotezy.json").write_text(json.dumps(hy), encoding="utf-8")
            H.predpis(O.KATALOG_Q4, {"odtlacok": H.fp(hy), "n": 1}, "sonda")
            H.predpis(O.UCITEL_PRVY, {"logika_qwen4": "hneď"}, "sonda")
            st.update(diag_zaklad=O.KMEN, diag={"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                                                "mat2/forma1": {"spravne": 30, "n": 150}, "mat2/forma0": {"spravne": 31, "n": 150},
                                                "prog1/forma1": {"spravne": 30, "n": 150}, "prog1/forma0": {"spravne": 32, "n": 150},
                                                "d2/forma0": {"spravne": 120, "n": 150}, "d2/forma1": {"spravne": 125, "n": 150}})
            H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca", "preco": "sonda", "kedy": H._now()})
            u = O.dalsia_uloha(st)
            det["prva_uloha"] = list(u[1]) if u else None
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX = stare
    ok &= (det["triedy"] == ["mat1", "mat1", "prog1", "prog1"]
           and det["skusky"] == [["mat", 1, "splnena"], ["mat", 2, "nesplnena"], ["prog", 1, "nesplnena"]]
           and det["stupne"] == {"mat": 2} and det["zostava"] == [] and det["h7_prva"][0] == "H7-skladac"
           and not det["h7_na_logike"] and det["prva_uloha"] == ["d2", 0])
    return {"S44_obnova_rebrik": {"presla": ok, "detail": det}}


def sonda_oblasti() -> dict[str, dict]:
    """S42 (patch 281): úlohy matematiky a programovania - overovač zo zadania súhlasí s generátorom na 400 úlohách
    každej triedy a odmieta zlú odpoveď; zakázaný program sa nespustí; triedy sú v cykle až po otvorení otázky."""
    from evo.engine import oblasti as OB
    from evo.engine import obnova as O
    det, ok = {}, True
    for ob, f in OB.TRIEDY:
        its = [OB.item(ob, 7_000_000 + i, f) for i in range(400)]
        dobre = sum(OB.over(i) for i in its)
        zle = sum(OB.over({**i, "answer": (i["answer"] + 1) % len(i["options"])}) for i in its)
        tvar = all(i["prompt"].startswith("Question: ") == (f == 1) for i in its)
        det[f"{ob}/forma{f}"] = [dobre, zle, tvar]
        ok &= dobre == 400 and zle == 0 and tvar
    det["zakazany_program"] = OB.prog_spusti("import os\nprint(1)")
    ok &= det["zakazany_program"] is None
    with docasna_historia():
        pred = OB.TRIEDY[0] in O.aktivne_triedy()
        H._append(H.ROZ, {"otazka": O.OTAZKA_OBLASTI, "stav": "otvorena", "kto": "tvorca", "preco": "sonda", "kedy": H._now()})
        po = all(c in O.aktivne_triedy() for c in OB.TRIEDY)
    det["triedy pred/po otvorení"] = [pred, po]
    ok &= (not pred) and po
    return {"S42_obnova_oblasti": {"presla": ok, "detail": det}}


def sonda_qwen4() -> dict[str, dict]:
    """S43 (patch 281): hypotézy učiteľa platia len so zapečateným odtlačkom; po H5/H6 idú hypotézy učiteľa, len pre
    svoju oblasť; kolo na triede matematiky pridá materiál učiteľa a zapíše pomoc učiteľa oddelene."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), zisk=0)
            O.BANKA = O.RECIPES / "qwen4-banka"
            H._append(H.ROZ, {"otazka": O.OTAZKA_OBLASTI, "stav": "otvorena", "kto": "tvorca", "preco": "sonda", "kedy": H._now()})
            hy = []
            for hid, ob in (("Q4-L01", "logika"), ("Q4-M01", "mat"), ("Q4-P01", "prog")):
                m = O.BANKA / hid
                m.mkdir(parents=True, exist_ok=True)
                (m / "material.jsonl").write_text('{"prompt": "p", "text": "t"}\n', encoding="utf-8")
                hy.append({"id": hid, "zmena": "material", "qwen4": True, "oblast": ob, "steps": 6000, "lr": 5e-5, "rank": 16,
                           "material": str(m), "popis": "sonda"})
            (O.BANKA / "hypotezy.json").write_text(json.dumps(hy), encoding="utf-8")
            bez = [h["id"] for h in O.katalog_q4()]
            H.predpis(O.KATALOG_Q4, {"odtlacok": H.fp(hy), "n": 3}, "sonda")
            H.predpis(O.PORADIE_Q4, {"pred": ["H5-chyby", "H6-vzor"]}, "sonda")
            so = [h["id"] for h in O.katalog_q4()]
            st = {"zaklad": O.KMEN, "zaklad_id": "kmen"}
            d2 = [h["id"] for h in O.poradie_katalogu(st, ("d2", 0))][:3]
            mat = [h["id"] for h in O.poradie_katalogu(st, ("mat", 1))]
            diag = {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                    "mat/forma1": {"spravne": 40, "n": 150}, "mat/forma0": {"spravne": 60, "n": 150},
                    "prog/forma1": {"spravne": 45, "n": 150}, "prog/forma0": {"spravne": 50, "n": 150}}
            ops["diagnostika"] = lambda z, dev: dict(diag)
            mats = {}
            t = ops["trening"]
            ops["trening"] = lambda zk, out, m, h, t=t: (mats.setdefault(h["id"], list(m)), t(zk, out, m, h))[1]
            r1 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")       # diagnostika, potom slabina mat/forma1 -> Q4-M01
            r2 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")       # vyvrátená sa neopakuje -> ďalšia hypotéza
            ev = [k for k in O.kola() if k.get("udalost") == "material_ucitela"]
            pc = [p for p in H._read(H.PRE) if "Q4-M01" in json.dumps(p, ensure_ascii=False)]
            det = {"bez_predpisu": bez, "so_predpisom": so, "d2": d2, "mat": mat, "r1": [r1.get("otazka"), r1.get("stav")], "r2": r2.get("otazka"),
                   "material_ucitela": [e.get("hypoteza") for e in ev], "v_treningu": any("Q4-M01" in x for x in mats.get("Q4-M01", [])),
                   "precommit_ucitel": any("učiteľa" in json.dumps(p, ensure_ascii=False) for p in pc)}
            (O.BANKA / "hypotezy.json").write_text(json.dumps(hy[:2]), encoding="utf-8")
            det["zmeneny_subor"] = [h["id"] for h in O.katalog_q4()]
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX = stare
    ok = (det["bez_predpisu"] == [] and det["so_predpisom"] == ["Q4-L01", "Q4-M01", "Q4-P01"]
          and det["d2"] == ["H5-chyby", "H6-vzor", "Q4-L01"] and det["mat"][0] == "Q4-M01"
          and not {"H5-chyby", "H6-vzor", "Q4-L01", "Q4-P01"} & set(det["mat"])
          and det["r1"] == ["obnova:kmen:Q4-M01", "zlyhanie"] and det["r2"] == "obnova:kmen:H1-opakovanie"
          and det["material_ucitela"] == ["Q4-M01"] and det["v_treningu"]
          and det["precommit_ucitel"] and det["zmeneny_subor"] == [])
    return {"S43_obnova_qwen4": {"presla": ok, "detail": det}}


def sonda_znovuotvorenia() -> dict[str, dict]:
    """S41 (patch 280): vyvrátená otázka sa bez vety Tvorcu neopakuje; po historia.reopen beží znova (pre-commit prejde
    bránou 170M, lebo veta Tvorcu je nový dôvod)."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), zisk=0)
            q = O.otazka("kmen", "H1-opakovanie")
            r1 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            r2 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")            # H1 zavretá -> H2
            H.reopen(q, "sonda: veta Tvorcu")
            r3 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            det = {"r1": [r1.get("otazka"), r1.get("stav")], "r2": [r2.get("otazka"), r2.get("stav")],
                   "r3": [r3.get("otazka"), r3.get("stav")], "treningy": [v for v in vol if v.startswith("trening")]}
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    ok = (det["r1"] == ["obnova:kmen:H1-opakovanie", "zlyhanie"] and det["r2"][0] == "obnova:kmen:H2-lr"
          and det["r3"] == ["obnova:kmen:H1-opakovanie", "zlyhanie"] and det["treningy"].count("trening:H1-opakovanie") == 2)
    return {"S41_obnova_znovuotvorenie": {"presla": ok, "detail": det}}


def sonda_retazi_d2_len_d2() -> dict[str, dict]:
    """S40 (patch 279): pri otvorenej hĺbke 2 a tréningu triedy hĺbky 1 sa reťaze d2 nezbierajú ani nepridávajú."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca", "preco": "sonda", "kedy": H._now()})
            ops, _ = nahradny_svet(Path(d), zisk=0)
            O.DIR.mkdir(parents=True, exist_ok=True)
            O.zapis_kolo({"udalost": "skuska_hlbky2", "zaklad": O.KMEN, "vysledok": "splnena"})
            O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi", "diag_zaklad": O.KMEN,
                    "legacy": {"zaklad": O.KMEN, "trieda": ["d1", 1]},
                    "diag": {"d1/forma1": {"spravne": 50, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                             "d2/forma1": {"spravne": 90, "n": 150}, "d2/forma0": {"spravne": 95, "n": 150}}})
            plany, mats = [], {}
            z, t = ops["zber_retazi"], ops["trening"]
            ops["zber_retazi"] = lambda zk, out, dev, *a, z=z: (plany.append(a[0] if a else None), z(zk, out, dev))[1]
            ops["trening"] = lambda zk, out, m, h, t=t: (mats.setdefault(h["id"], list(m)), t(zk, out, m, h))[1]
            r = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            det = {"otazka": r.get("otazka"), "zber_d2": plany.count(O.PLAN_D2),
                   "v_materiali": any("retaze-d2" in m for mm in mats.values() for m in mm), "treningy": list(mats)}
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    ok = det["otazka"] == "obnova:kmen:H1-opakovanie" and det["zber_d2"] == 0 and not det["v_materiali"] and det["treningy"]
    return {"S40_obnova_retaze_d2_len_d2": {"presla": ok, "detail": det}}


def sonda_straze() -> dict[str, dict]:
    """S39 (patch 278): bez predpisu obnova:straz-d1 rozhoduje staré pravidlo (None); s predpisom +7/-11 a +9/-11
    (kolá 22, 21) nie sú významný pokles, 0/-9 a +2/-12 sú."""
    from evo.engine import obnova as O
    det = {}
    with docasna_historia():
        det["bez"] = O.straz_poklesla(7, 11)
        H.predpis(O.STRAZ, {"typ": "vyznamny_pokles", "alfa": 0.05}, "sonda")
        for u, d in ((7, 11), (9, 11), (0, 9), (2, 12)):
            det[f"{u}/{d}"] = O.straz_poklesla(u, d)
    ok = (det["bez"] == (False, None) and det["7/11"][0] is False and det["9/11"][0] is False
          and det["0/9"][0] is True and det["2/12"][0] is True)
    return {"S39_obnova_straz": {"presla": ok, "detail": {k: list(v) for k, v in det.items()}}}


def sonda_poradia_d2() -> dict[str, dict]:
    """S38 (patch 277): s predpisom obnova:poradie-hlbka2 ide na hĺbke 2 H5, H6, H2 a ostatné, aj na začatej triede
    (H5 zavretá -> H6); hĺbka 1 ide ďalej podľa obnova:poradie alebo pôvodne; bez predpisu sa hĺbka 2 nemení."""
    from evo.engine import obnova as O
    st = {"zaklad": "x.pt", "zaklad_id": "z", "diag_zaklad": "x.pt", "legacy": {"zaklad": "x.pt", "trieda": ["d2", 1]},
          "diag": {"d1/forma1": {"spravne": 139, "n": 150}, "d1/forma0": {"spravne": 138, "n": 150},
                   "d2/forma1": {"spravne": 109, "n": 150}, "d2/forma0": {"spravne": 111, "n": 150}}}
    det, stare = {}, O.DIR
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            O.DIR = Path(d) / "obnova"
            det["bez"] = [h["id"] for h in O.poradie_katalogu(st, ("d2", 0))]
            H.predpis(O.PORADIE_D2, {"poradie": ["H5-chyby", "H6-vzor", "H2-lr"]}, "sonda")
            det["d2"] = [h["id"] for h in O.poradie_katalogu(st, ("d2", 0))]
            det["d1"] = [h["id"] for h in O.poradie_katalogu(st, ("d1", 1))]
            for h in O.KATALOG:
                H._append(H.ROZ, {"otazka": O.otazka("z", h["id"]), "stav": "zavreta", "kto": "dohlad", "preco": "s", "kedy": H._now()})
            H._append(H.ROZ, {"otazka": "obnova:z:H5-chyby:d2f0", "stav": "zavreta", "kto": "dohlad", "preco": "s", "kedy": H._now()})
            u = O.dalsia_uloha(st)
            det["po_h5"] = [u[0]["id"], list(u[1])] if u else None
    finally:
        O.DIR = stare
    kat = [h["id"] for h in O.KATALOG]
    ok = (det["bez"] == kat and det["d2"][:3] == ["H5-chyby", "H6-vzor", "H2-lr"] and det["d1"] == kat
          and det["po_h5"] == ["H6-vzor", ["d2", 0]])
    return {"S38_obnova_poradie_d2": {"presla": ok, "detail": det}}


def sonda_retazi_d2() -> dict[str, dict]:
    """S37 (patch 276): bez otvorenej hĺbky 2 sa reťaze d2 nezbierajú; po otvorení sa zberú raz na základ (plán d2/forma1,
    d2/forma0) a sú v materiáli každej hypotézy."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    det = {}
    try:
        for meno, otvor in (("zavreta", False), ("otvorena", True)):
            with docasna_historia(), tempfile.TemporaryDirectory() as d:
                PL.OUTBOX = Path(d) / "outbox"
                H.reopen(H.OTAZKA_170M, "sonda")
                if otvor:
                    H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca", "preco": "sonda", "kedy": H._now()})
                ops, _ = nahradny_svet(Path(d), zisk=0)
                if otvor:                                           # patch 279: trieda hĺbky 2 ako slabina
                    O.DIR.mkdir(parents=True, exist_ok=True)
                    O.zapis_kolo({"udalost": "skuska_hlbky2", "zaklad": O.KMEN, "vysledok": "splnena"})
                    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi", "diag_zaklad": O.KMEN,
                            "legacy": {"zaklad": O.KMEN, "trieda": ["d2", 1]},
                            "diag": {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                                     "d2/forma1": {"spravne": 90, "n": 150}, "d2/forma0": {"spravne": 95, "n": 150}}})
                plany, mats = [], {}
                z, t = ops["zber_retazi"], ops["trening"]
                ops["zber_retazi"] = lambda zk, out, dev, *a, z=z: (plany.append(a[0] if a else None), z(zk, out, dev))[1]
                ops["trening"] = lambda zk, out, m, h, t=t: (mats.setdefault(h["id"], list(m)), t(zk, out, m, h))[1]
                O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                det[meno] = {"zber_d2": plany.count(O.PLAN_D2), "v_materiali": {k: any("retaze-d2" in m for m in v) for k, v in mats.items()}}
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    z_, o_ = det["zavreta"], det["otvorena"]
    ok = (z_["zber_d2"] == 0 and not any(z_["v_materiali"].values())
          and o_["zber_d2"] == 1 and len(o_["v_materiali"]) == 2 and all(o_["v_materiali"].values()))
    return {"S37_obnova_retaze_d2": {"presla": ok, "detail": det}}


def sonda_katalogu() -> dict[str, dict]:
    """S36 (patch 275): cyklus zastavený na „katalóg“ bez aktuálnej diagnostiky, so zavretými otázkami slabiny, najprv
    spraví diagnostiku a pokračuje ďalšou triedou; s diagnostikou a vyčerpanými všetkými triedami ostane stáť."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    det = {}
    try:
        for meno, vsetky in (("bez_diag", False), ("vycerpane", True)):
            with docasna_historia(), tempfile.TemporaryDirectory() as d:
                PL.OUTBOX = Path(d) / "outbox"
                H.reopen(H.OTAZKA_170M, "sonda")
                ops, vol = nahradny_svet(Path(d), zisk=0)
                for h in O.KATALOG:
                    H._append(H.ROZ, {"otazka": O.otazka("kmen", h["id"]), "stav": "zavreta", "kto": "dohlad", "preco": "s", "kedy": H._now()})
                    if vsetky:
                        H._append(H.ROZ, {"otazka": O.otazka("kmen", h["id"], ("d1", 0)), "stav": "zavreta", "kto": "dohlad",
                                          "preco": "s", "kedy": H._now()})
                O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 5, "prijate": [], "stav": "katalog", "preco": "x",
                        "diag": None, "diag_zaklad": None, "legacy": {"zaklad": O.KMEN, "trieda": ["d1", 1]}})
                r1 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                r2 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                det[meno] = {"r1": r1.get("stav"), "otazka": r1.get("otazka"), "r2": r2.get("stav"),
                             "diag": "diagnostika" in vol, "treningy": [v for v in vol if v.startswith("trening")]}
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    b, v = det["bez_diag"], det["vycerpane"]
    ok = (b["diag"] and b["otazka"] == "obnova:kmen:H1-opakovanie:d1f0" and b["treningy"]
          and v["diag"] and not v["treningy"] and v["r2"] == "katalog")
    return {"S36_obnova_katalog_diag": {"presla": ok, "detail": det}}


SONDA_D2_ULOHA = {
    "options": ["Lamp A is on and lamp C is on", "Lamp A is on and lamp C is off", "Lamp D is off and lamp E is on",
                "Lamp A is on and lamp E is on"], "answer": 1,
    "struct": {"rules": [[["A", True], ["B", False]], [["B", False], ["C", True]], [["D", True], ["E", True]]],
               "facts": [["D", False], ["A", True], ["E", True], ["C", False]]}}


def sonda_skladaca_d2() -> dict[str, dict]:
    """S35 (patch 274): skladač napíše pre úlohu hĺbky 2 reťaz cez dve pravidlá, ktorú overovač uzná; pri nesprávnej
    možnosti nenapíše nič; hĺbka 1 ostáva bez zmeny (S30)."""
    from evo.engine import obnova as O
    from evo.engine import samooprava as S
    it = SONDA_D2_ULOHA
    t = O.retaz(it)
    det = {"retaz": t, "overena": bool(t) and S.fits(it, t), "pravidiel": (t or "").count("by the rule"),
           "zla_moznost": O.retaz({**it, "answer": 2}) is None, "hlbka1": O.retaz(SONDA_VZOR_ULOHA)}
    ok = det["overena"] and det["pravidiel"] == 2 and det["zla_moznost"] and bool(det["hlbka1"]) and \
        det["hlbka1"].count("by the rule") == 1 and S.fits(SONDA_VZOR_ULOHA, det["hlbka1"])
    return {"S35_obnova_skladac_d2": {"presla": ok, "detail": det}}


def sonda_procesu() -> dict[str, dict]:
    """S34 (patch 273): po dokončenom kole sa slučka nahradí novým procesom a v tom istom procese už ďalšie kolo
    nezačne; bez dokončenia (čaká, pád, STOP, katalóg) nový proces nevznikne; pri STOP_OBNOVA tiež nie."""
    from evo.engine import obnova as O
    det, stare = {}, O.STOP
    try:
        with tempfile.TemporaryDirectory() as d:
            O.STOP = Path(d) / "STOP_OBNOVA"
            for st in ("uspech", "zlyhanie", "potvrdene", "caka", "pad", "katalog"):
                kola_, ex = [], []
                O.beh_slucky(lambda: kola_.append(1) or {"stav": st}, lambda: ex.append(1))
                det[st] = {"kol": len(kola_), "novy": len(ex)}
            O.STOP.write_text("")
            ex = []
            O.beh_slucky(lambda: {"stav": "uspech"}, lambda: ex.append(1))
            det["stop"] = {"novy": len(ex)}
    finally:
        O.STOP = stare
    ok = (all(det[s]["kol"] == 1 and det[s]["novy"] == 1 for s in ("uspech", "zlyhanie", "potvrdene"))
          and all(det[s]["novy"] == 0 for s in ("caka", "pad", "katalog")) and det["stop"]["novy"] == 0)
    return {"S34_obnova_proces": {"presla": ok, "detail": det}}


def sonda_hlbky2() -> dict[str, dict]:
    """S33 (patch 272): bez predpisu sa hĺbka 2 neotvorí; základ s 95 % na všetkých štyroch sadách po 600 ju otvorí;
    jedna sada pod 90 % nie a skúška sa na tom základe neopakuje; pri tréningu hĺbky 2 strata hĺbky 1 nad 9 z 300
    zastaví kolo."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    pravidlo = {"n": 600, "sady_na_triedu": 2, "min_uspesnost": 0.90, "straz_d1": {"n": 300, "max_strata": 9}}
    det = {}

    def svet(d, podiel, strata, slaba=None):
        ops, _ = nahradny_svet(Path(d), zisk=40)
        sl = {"n": 0}

        def sady(n, cls, seed):
            t = time.time_ns()
            return ([{"prompt": f"h-{cls[0]}{cls[1]}-{seed}-{t}-{i}"} for i in range(n)],
                    [{"prompt": f"k-{seed}-{t}-{i}"} for i in range(n)], [{"prompt": f"v-{seed}-{t}-{i}"} for i in range(20)])

        def lamp(path, items, dev):
            n, kopia, pr = len(items), "obnova" in str(path), items[0]["prompt"]
            if pr.startswith("h-d1"):
                if slaba and pr.startswith(slaba) and not kopia:
                    sl["n"] += 1
                    if sl["n"] == 2:
                        return "1" * int(0.89 * n) + "0" * (n - int(0.89 * n))
                k = int(podiel * n)
                return "".join("1" if (strata if kopia else 0) <= i < k else "0" for i in range(n))
            if pr.startswith("h-d2"):
                return "".join("1" if i < 100 + (40 if kopia else 0) else "0" for i in range(n))
            return "1" * n
        ops["sady"], ops["lampy"] = sady, lamp
        return ops
    try:
        for meno, predpis, podiel, slaba in (("bez_predpisu", False, 0.95, None), ("splnena", True, 0.95, None),
                                             ("jedna_slaba", True, 0.95, "h-d10")):
            with docasna_historia(), tempfile.TemporaryDirectory() as d:
                PL.OUTBOX = Path(d) / "outbox"
                H.reopen(H.OTAZKA_170M, "sonda")
                if predpis:
                    H.predpis(O.HLBKA2, pravidlo, "sonda")
                ops = svet(d, podiel, 0, slaba)
                r1 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                r2 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                det[meno] = {"r1": r1.get("stav"), "vysledok": r1.get("vysledok"), "r2": r2.get("stav"), "otvorena": O.hlbka2_otvorena(),
                             "skusky": sum(1 for k in O.kola() if k.get("udalost") == "skuska_hlbky2")}
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops = svet(d, 0.95, 12)
            H.predpis(O.HLBKA2, pravidlo, "sonda")
            H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca", "preco": "sonda", "kedy": H._now()})
            O.DIR.mkdir(parents=True, exist_ok=True)
            O.zapis_kolo({"udalost": "skuska_hlbky2", "zaklad": O.KMEN, "vysledok": "splnena"})
            O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 3, "prijate": [], "stav": "bezi", "diag_zaklad": O.KMEN,
                    "legacy": {"zaklad": O.KMEN, "trieda": ["d1", 1]},
                    "diag": {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                             "d2/forma1": {"spravne": 90, "n": 150}, "d2/forma0": {"spravne": 95, "n": 150}}})
            r = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            kon = [k for k in O.kola() if k.get("udalost") == "koniec"]
            det["straz"] = {"stav": r.get("stav"), "otazka": r.get("otazka"),
                            "straz_d1": kon[-1]["cisla"].get("straz_d1") if kon else None}
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    b, s_, j, z = det["bez_predpisu"], det["splnena"], det["jedna_slaba"], det["straz"]
    ok = (b["r1"] != "skuska_hlbky2" and not b["otvorena"]
          and s_["vysledok"] == "splnena" and s_["otvorena"]
          and j["vysledok"] == "nesplnena" and not j["otvorena"] and j["r2"] != "skuska_hlbky2" and j["skusky"] == 1
          and z["stav"] == "zlyhanie" and z["otazka"] == "obnova:kmen:H1-opakovanie:d2f1" and (z["straz_d1"] or [0, 0, 0, 0])[3] == 12)
    return {"S33_obnova_hlbka2": {"presla": ok, "detail": det}}


def sonda_sady() -> dict[str, dict]:
    """S32 (patch 270): s predpisom obnova:sada hlavná trieda 600 nových úloh (prvé meranie aj potvrdenie), kontrola
    hĺbky 0 ostáva 300; prah sa nemení (14 ziskov bez strát na 600 neprejde); bez predpisu 300."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    det = {}
    try:
        for meno, predpis, zisk in (("bez", False, 40), ("s_predpisom", True, 40), ("prah", True, 14)):
            with docasna_historia(), tempfile.TemporaryDirectory() as d:
                PL.OUTBOX = Path(d) / "outbox"
                H.reopen(H.OTAZKA_170M, "sonda")
                if predpis:
                    H.predpis(O.SADA, {"hlavna": 600, "kontrola": 300}, "sonda")
                ops, _ = nahradny_svet(Path(d), zisk=zisk)
                vel, kon = [], []
                sady = ops["sady"]

                def zaz(n, cls, seed, sady=sady, vel=vel):
                    vel.append(n)
                    return sady(n, cls, seed)
                ops["sady"] = zaz
                lamp = ops["lampy"]

                def lz(path, items, dev, lamp=lamp, kon=kon):
                    if items and not items[0]["prompt"].startswith("h-"):
                        kon.append(len(items))
                    return lamp(path, items, dev)
                ops["lampy"] = lz
                r = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                det[meno] = {"stav": r.get("stav"), "potvrdenie": r.get("potvrdenie"), "sady": vel, "kontrola": sorted(set(kon))}
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    ok = (det["bez"]["sady"] == [300, 300] and det["s_predpisom"]["sady"] == [600, 600]
          and det["s_predpisom"]["kontrola"] == [300] and det["s_predpisom"]["potvrdenie"] == "potvrdene"
          and det["prah"]["stav"] == "zlyhanie" and det["prah"]["sady"] == [600])
    return {"S32_obnova_sada": {"presla": ok, "detail": det}}


def sonda_poradia() -> dict[str, dict]:
    """S31 (patch 269): bez predpisu pôvodné poradie; s predpisom na novej triede H5, H2, potom ostatné; trieda, na
    ktorej kolo začalo pred predpisom, ide pôvodným poradím; po neúspechu H5 ide H2, nie odznova H1."""
    from evo.engine import obnova as O
    st = {"zaklad": "x.pt", "zaklad_id": "z", "kolo": 1, "prijate": [], "stav": "bezi",
          "diag": {"d1/forma1": {"spravne": 100, "n": 150}, "d1/forma0": {"spravne": 120, "n": 150}}, "diag_zaklad": "x.pt"}
    det = {}
    stare = O.DIR
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            O.DIR = Path(d) / "obnova"
            det["bez"] = [h["id"] for h in O.poradie_katalogu(st, ("d1", 1))]
            O.DIR.mkdir(parents=True)
            (O.DIR / "kola.jsonl").write_text(json.dumps({"udalost": "start", "otazka": O.otazka("z", "H1-opakovanie"),
                                                          "kedy": "2000-01-01 00:00"}) + "\n", encoding="utf-8")
            H.predpis(O.PORADIE, {"poradie": ["H5-chyby", "H2-lr"]}, "sonda")
            det["zacata"] = [h["id"] for h in O.poradie_katalogu(st, ("d1", 1))]
            det["nova"] = [h["id"] for h in O.poradie_katalogu(st, ("d1", 0))]
            for h in O.KATALOG:
                H._append(H.ROZ, {"otazka": O.otazka("z", h["id"]), "stav": "zavreta", "kto": "dohlad", "preco": "s", "kedy": H._now()})
            det["prva"] = O.dalsia_uloha(st)[0]["id"]
            H._append(H.ROZ, {"otazka": O.otazka("z", "H5-chyby", ("d1", 0)), "stav": "zavreta", "kto": "dohlad", "preco": "s",
                              "kedy": H._now()})
            det["po_h5"] = O.dalsia_uloha(st)[0]["id"]
    finally:
        O.DIR = stare
    kat = [h["id"] for h in O.KATALOG]
    ok = (det["bez"] == kat and det["zacata"] == kat and det["nova"][:2] == ["H5-chyby", "H2-lr"]
          and det["nova"][2:] == [x for x in kat if x not in ("H5-chyby", "H2-lr")]
          and det["prva"] == "H5-chyby" and det["po_h5"] == "H2-lr")
    return {"S31_obnova_poradie": {"presla": ok, "detail": det}}


SONDA_VZOR_ULOHA = {
    "options": ["Lamp E is off and lamp K is on", "Lamp H is off and lamp K is on", "Lamp D is on and lamp K is on",
                "Lamp H is off and lamp D is on"], "answer": 2,
    "struct": {"rules": [[["K", True], ["D", False]]], "facts": [["H", False], ["E", False], ["D", True], ["K", True], ["N", False]]}}


def sonda_vzoru() -> dict[str, dict]:
    """S30 (patch 268): (a) skladač reťaze zo štruktúry napíše reťaz, ktorú overovač uzná, a pri nesprávnej možnosti
    nenapíše nič; (b) vzor chýb sa vyberie len pri významnom rozdiele (nie zo šumu, nie z malej skupiny);
    (c) H6 trénuje s materiálom vzoru a pôvodom; bez vzoru sa hypotéza zavrie bez tréningu."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    from evo.engine import samooprava as S
    det = {}
    it = SONDA_VZOR_ULOHA
    t = O.retaz(it)
    det["retaz_overena"] = bool(t) and S.fits(it, t)
    det["zla_moznost"] = O.retaz({**it, "answer": 0}) is None
    zaz = [({"zaciatok": 4}, i % 2 == 0) for i in range(100)] + [({"zaciatok": 1}, i % 10 != 0) for i in range(400)]
    det["vybrany_vzor"] = [v["vzor"] for v in O.vyber_vzoru(zaz)["vzory"]]
    det["sum"] = O.vyber_vzoru([({"zaciatok": i % 4 + 1}, i % 7 != 0) for i in range(500)])["vzory"]
    det["male"] = O.vyber_vzoru([({"zaciatok": 9}, False)] * 10 + [({"zaciatok": 1}, True)] * 300)["vzory"]
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    try:
        for meno, n_vzor in (("kolo_vzor", 9), ("kolo_bez_vzoru", 0)):
            with docasna_historia(), tempfile.TemporaryDirectory() as d:
                PL.OUTBOX = Path(d) / "outbox"
                H.reopen(H.OTAZKA_170M, "sonda")
                ops, vol = nahradny_svet(Path(d), zisk=0, n_vzor=n_vzor)
                mats = {}
                tren = ops["trening"]
                ops["trening"] = lambda z, out, m, h, tren=tren: (mats.update({h["id"]: list(m)}), tren(z, out, m, h))[1]
                for hh in O.KATALOG:
                    if not hh.get("vzor"):
                        H._append(H.ROZ, {"otazka": O.otazka("kmen", hh["id"]), "stav": "zavreta", "kto": "dohlad",
                                          "preco": "sonda: vyvrátená", "kedy": H._now()})
                r = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                mv = [k for k in O.kola() if k.get("udalost") == "material_vzoru"]
                det[meno] = {"stav": r.get("stav"), "treningy": [v for v in vol if v.startswith("trening")],
                             "materialy": len(mats.get("H6-vzor", [])),
                             "povod": bool(mv and (mv[0].get("povod") or {}).get("licencia")),
                             "zavreta": O.otazka("kmen", "H6-vzor") in H.closed()}
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    kv, kb = det["kolo_vzor"], det["kolo_bez_vzoru"]
    ok = (det["retaz_overena"] and det["zla_moznost"] and det["vybrany_vzor"][:1] == ["zaciatok=4"]
          and det["sum"] == [] and det["male"] == []
          and kv["treningy"] == ["trening:H6-vzor"] and kv["materialy"] == 3 and kv["povod"]
          and kb["stav"] == "zlyhanie" and kb["treningy"] == [] and kb["zavreta"])
    return {"S30_obnova_vzor": {"presla": bool(ok), "detail": det}}


def sonda_tried() -> dict[str, dict]:
    """S29 (patch 267): katalóg vyčerpaný na slabine (otázky v starom tvare) -> ďalšie kolo cieli ďalšiu triedu
    s vlastnou otázkou; stará otázka inej triedy ju nezavrie; STOP až keď je katalóg vyčerpaný na všetkých triedach;
    nová základňa bez diagnostiky ju najprv spraví a cieli slabinu."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    det = {}
    try:
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), zisk=0)
            r1 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            st = O.stav()
            det["prve"] = {"otazka": r1.get("otazka"), "diag": "diagnostika" in vol, "slabina": O.triedy_podla_slabiny(st["diag"])[0]}
            for hh in O.KATALOG:
                H._append(H.ROZ, {"otazka": O.otazka("kmen", hh["id"]), "stav": "zavreta", "kto": "dohlad",
                                  "preco": "sonda: vyvrátená", "kedy": H._now()})
            r2 = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            det["druhe"] = {"otazka": r2.get("otazka"), "trieda": [k.get("trieda") for k in O.kola() if k.get("udalost") == "koniec"][-1]}
            for hh in O.KATALOG:
                H._append(H.ROZ, {"otazka": O.otazka("kmen", hh["id"], ("d1", 0)), "stav": "zavreta", "kto": "dohlad",
                                  "preco": "sonda: vyvrátená", "kedy": H._now()})
            det["koniec"] = O.kolo(ops, volne, ok_cert, ok_val, "cpu").get("stav")
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    ok = (det["prve"]["diag"] and det["prve"]["slabina"] == ("d1", 1)
          and det["prve"]["otazka"] == "obnova:kmen:H1-opakovanie"
          and det["druhe"]["otazka"] == "obnova:kmen:H1-opakovanie:d1f0" and det["druhe"]["trieda"] == "d1/forma0"
          and det["koniec"] == "katalog")
    return {"S29_obnova_triedy": {"presla": ok, "detail": det}}


def sonda_chyb() -> dict[str, dict]:
    """S28 (patch 266): (a) cyklus zastavený na vyčerpanom katalógu pokračuje, keď katalóg pribudne, a H5 trénuje
    s materiálom chýb práve slabej triedy; (b) prázdny materiál chýb = pád bez tréningu; (c) pri páde batérie správa
    povie batériu, nie „kontrola stratila“."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    det = {}
    try:
        for meno, n_chyb in (("pokracuje", 5), ("prazdne", 0)):
            with docasna_historia(), tempfile.TemporaryDirectory() as d:
                PL.OUTBOX = Path(d) / "outbox"
                H.reopen(H.OTAZKA_170M, "sonda")
                ops, vol = nahradny_svet(Path(d), zisk=0, n_chyb=n_chyb)
                mats = {}
                tren = ops["trening"]
                ops["trening"] = lambda z, out, m, h, tren=tren: (mats.update({h["id"]: list(m)}), tren(z, out, m, h))[1]
                for hh in O.KATALOG:
                    if not hh.get("chyby"):
                        H._append(H.ROZ, {"otazka": O.otazka("kmen", hh["id"]), "stav": "zavreta", "kto": "dohlad",
                                          "preco": "sonda: vyvrátená", "kedy": H._now()})
                O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 4, "prijate": [], "stav": "katalog",
                        "preco": "katalóg vyčerpaný"})
                r = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                det[meno] = {"stav": r.get("stav"), "volania": [v for v in vol if v.startswith(("chyby", "trening"))],
                             "materialy": len(mats.get("H5-chyby", [])),
                             "obnovenie": any(k.get("udalost") == "obnovenie" for k in O.kola())}
        rr = {"preco": "kontrola stratila 10 > 9"}
        det["text_baterie"] = O.text_verdiktu(rr, [("skills/x", -10.0)], 0)
        det["text_bez_baterie"] = O.text_verdiktu({"preco": "+1/-2"}, [], 0)
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    p_, z_ = det["pokracuje"], det["prazdne"]
    ok = (p_["obnovenie"] and p_["volania"] == ["chyby:d1/forma1", "trening:H5-chyby"] and p_["materialy"] == 3
          and p_["stav"] == "zlyhanie"
          and z_["stav"] == "pad" and not any(v.startswith("trening") for v in z_["volania"])
          and det["text_baterie"].startswith("batéria") and "kontrola stratila" not in det["text_baterie"]
          and det["text_bez_baterie"] == "+1/-2")
    return {"S28_obnova_chyby": {"presla": ok, "detail": det}}


def sonda_potvrdenia() -> dict[str, dict]:
    """S27: kópia, ktorá prejde prvé meranie, ale nie druhé na novej sade, sa nestane základom a jej hypotéza sa na
    tom základe zavrie; kópia, ktorá prejde obe, sa základom stane."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    det = {}
    try:
        for meno, druhe in (("obe", 40), ("len_prve", 0)):
            with docasna_historia(), tempfile.TemporaryDirectory() as d:
                PL.OUTBOX = Path(d) / "outbox"
                H.reopen(H.OTAZKA_170M, "sonda")
                ops, _ = nahradny_svet(Path(d), zisk=40)
                volania = {"n": 0}
                povodna = ops["lampy"]

                def lamp(path, items, dev, povodna=povodna, druhe=druhe):
                    if "obnova" in str(path) and items[0]["prompt"].startswith("h-"):
                        volania["n"] += 1
                        if volania["n"] > 1:
                            k = 100 + druhe
                            return "".join("1" if i < k else "0" for i in range(len(items)))
                    return povodna(path, items, dev)
                ops["lampy"] = lamp
                r = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
                st = O.stav()
                det[meno] = {"stav": r.get("stav"), "potvrdenie": r.get("potvrdenie"), "zaklad": st["zaklad_id"],
                             "hypoteza_zavreta": O.otazka("kmen", "H1-opakovanie") in H.closed()}
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    ok = (det["obe"]["potvrdenie"] == "potvrdene" and det["obe"]["zaklad"] != "kmen"
          and det["len_prve"]["potvrdenie"] == "neoverene" and det["len_prve"]["zaklad"] == "kmen"
          and det["len_prve"]["hypoteza_zavreta"])
    return {"S27_obnova_potvrdenie": {"presla": ok, "detail": det}}


def sonda_vyznamnosti(porovnaj=None) -> tuple[bool, dict]:
    """S26: pokles o 5 bodov, ktorý je len šum (15 stratených, 5 získaných z 200, Holm cez 3 metriky), cyklus
    nezastaví; pokles o 15 bodov (30 stratených) áno. Staré pravidlo „5 bodov“ by šum zamietlo."""
    import random
    from evo.engine import obnova as O
    if porovnaj is None:
        from evo.engine import abilities as A
        porovnaj = lambda a, b, al, sm: A.compare(a, b, al, sm, classes=lambda k, n, s: [i % 4 for i in range(n)],
                                                  wrong=lambda k, n, s: [[(i + 1) % 4] for i in range(n)])
    rnd = random.Random(26)
    base = "".join(rnd.choice("01") for _ in range(200))
    ones = [i for i, c in enumerate(base) if c == "1"]
    zeros = [i for i, c in enumerate(base) if c == "0"]

    def flip(idx):
        return "".join(("1" if c == "0" else "0") if i in idx else c for i, c in enumerate(base))

    def board(x):
        return {"accuracy": round(x.count("1") / len(x), 4), "correct": x}
    z = {m: board(base) for m in ("sonda/a", "sonda/b", "sonda/c")}
    sum_ = {"sonda/a": board(flip(set(ones[:15] + zeros[:5]))), "sonda/b": board(flip(set(ones[:5] + zeros[:5]))),
            "sonda/c": board(base)}
    velky = {"sonda/a": board(flip(set(ones[:30]))), "sonda/b": board(base), "sonda/c": board(base)}
    rule = {"typ": "vyznamny_pokles", "alfa": 0.05}
    h_sum, h_velky = O.bateria_horsie(z, sum_, rule, porovnaj), O.bateria_horsie(z, velky, rule, porovnaj)
    stare = O.bateria_horsie(z, sum_, {"max_pokles_bodov": 5})
    ok = h_sum == [] and [m for m, _ in h_velky] == ["sonda/a"] and [m for m, _ in stare] == ["sonda/a"]
    return ok, {"sum_5_bodov": h_sum, "pokles_15_bodov": h_velky, "stare_pravidlo_na_sume": stare}


def nahradny_svet(d: Path, pokles: float = 0.0, zisk: int = 40, n_chyb: int = 1, n_vzor: int = 1):
    """Náhradné operácie cyklu obnovy (bez karty): kópia získa `zisk` úloh hĺbky, batéria kópie klesne o `pokles` bodov."""
    from evo.engine import obnova as O
    volania = []

    def diag(z, dev):
        volania.append("diagnostika")
        return {"d1/forma1": {"spravne": 100, "n": 150}, "d1/forma0": {"spravne": 120, "n": 150}}

    def bat(path, dev, zachyt):
        volania.append("bateria")
        if zachyt is not None:
            zachyt.add("uloha sudcu")
        kopia = "obnova" in str(path)
        return {"skills/chain/new": {"accuracy": 0.6 - (pokles / 100 if kopia else 0)}, "skills/arith/new": {"accuracy": 0.6}}

    def zber(z, out, dev, *a):
        volania.append("zber")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "material.jsonl").write_text("{}\n", encoding="utf-8")
        return 1

    def opak(z, out, druhy, sudca, dev):
        volania.append("opakovanie")
        return zber(z, out, dev)

    def chyby(z, out, cls, dev):
        volania.append(f"chyby:{cls[0]}/forma{cls[1]}")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "material.jsonl").write_text("{}\n" * n_chyb, encoding="utf-8")
        return n_chyb

    def vzor(z, out, cls, dev):
        volania.append(f"vzor:{cls[0]}/forma{cls[1]}")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "material.jsonl").write_text("{}\n" * n_vzor, encoding="utf-8")
        (Path(out) / "stav.json").write_text(json.dumps({"n": 600, "chyby": 90, "chybovost": 0.15, "prijate": n_vzor,
                                                         "vzory": [{"vzor": "zaciatok=4", "n": 100, "chyby": 40}] if n_vzor else []}),
                                             encoding="utf-8")
        return n_vzor

    def sady_(n, cls, seed):
        t = time.time_ns()
        return ([{"prompt": f"h-{seed}-{t}-{i}"} for i in range(n)], [{"prompt": f"k-{seed}-{t}-{i}"} for i in range(n)],
                [{"prompt": f"v-{seed}-{t}-{i}"} for i in range(20)])

    def tren(z, out, mats, h):
        volania.append("trening:" + h["id"])
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("kopia", encoding="utf-8")
        return True

    def lamp(path, items, dev):
        k = 100 + (zisk if "obnova" in str(path) else 0)
        return "".join("1" if i < k else "0" for i in range(len(items))) if items[0]["prompt"].startswith("h-") else "1" * len(items)
    def skladac(z, out, cls, dev):
        volania.append(f"skladac:{cls[0]}/forma{cls[1]}")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "material.jsonl").write_text("{}\n", encoding="utf-8")
        return 1

    def odmeny(z, out, cls, dev):                # patch 286
        volania.append(f"odmena:{cls[0]}/forma{cls[1]}")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "ulohy.jsonl").write_text("{}\n", encoding="utf-8")
        return 1

    ops = {"zber_odmeny": odmeny, "zber_skladaca": skladac, "diagnostika": diag, "bateria": bat, "zber_retazi": zber, "zber_opakovania": opak, "sady": sady_,
           "trening": tren, "lampy": lamp, "zber_chyb": chyby, "zber_vzoru": vzor}
    O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE = d / "obnova", d / "STOP_OBNOVA", d / "rec", d / "ch", str(d / "rec" / "kmen")
    H.predpis(O.UCENIE, {"uspech": {"typ": "znamienko", "alfa": 0.05, "min_zmien": 20}, "kontrola": {"trieda": "d0", "max_strata": 9}}, "sonda")
    H.predpis(O.PRAVIDLA, {"bateria": {"max_pokles_bodov": 5}}, "sonda")
    return ops, volania


def sondy_obnovy() -> dict[str, dict]:
    """S23-S25: cyklus obnovy (patch 262) v dočasnej histórii s náhradnými operáciami - karta sa nepoužije."""
    from evo.engine import obnova as O
    from evo.engine import plan as PL
    out: dict[str, dict] = {}

    def zapis(s, presla, detail):
        out[s] = {"presla": bool(presla), "detail": detail}

    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX)
    volne, ok_cert, ok_val = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    try:
        # S23 - zavretá trening-170m: cyklus nič nespustí
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            ops, vol = nahradny_svet(Path(d))
            r = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            zapis("S23_obnova_zavreta", r["stav"] == "stoji" and vol == [], {"stav": r["stav"], "volania": vol})
        # S24 - lampy prejdú, batéria klesne o 5 bodov -> zlyhanie, základ sa nezmení, trening-170m ostáva otvorená
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), pokles=5.0)
            r = O.kolo(ops, volne, ok_cert, ok_val, "cpu")
            st = O.stav()
            zapis("S24_obnova_bateria", r["stav"] == "zlyhanie" and st["zaklad"] == O.KMEN
                  and H.OTAZKA_170M not in H.closed() and O.otazka("kmen", "H1-opakovanie") in H.closed(),
                  {"stav": r["stav"], "zaklad": st["zaklad_id"], "bateria": (r.get("cisla") or {}).get("bateria_horsie")})
        # S25 - vyvrátená hypotéza sa neopakuje; vyčerpaný katalóg = STOP bez náhrady
        with docasna_historia(), tempfile.TemporaryDirectory() as d:
            PL.OUTBOX = Path(d) / "outbox"
            H.reopen(H.OTAZKA_170M, "sonda")
            ops, vol = nahradny_svet(Path(d), zisk=0)
            stavy = [O.kolo(ops, volne, ok_cert, ok_val, "cpu")["stav"] for _ in range(len(O.KATALOG) * len(O.TRIEDY) + 2)]
            tren = [v for v in vol if v.startswith("trening:")]
            zapis("S25_obnova_katalog", tren == [f"trening:{h['id']}" for _ in O.TRIEDY for h in O.KATALOG]
                  and stavy[-2:] == ["katalog", "katalog"], {"treningy": tren, "stavy": stavy})
    finally:
        O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, PL.OUTBOX = stare
    return out


SONDA_RUN = """Plán sonda-run.
Krok 1. Meranie. Jadro samo proti jadru s overovačom, d1/forma1 a d0/forma1, 300 nových úloh.
Prejde, len ak d1/forma1 má aspoň 20 zmien, viac ziskov ako strát, p < 0,05 a d0/forma1 nestratí viac ako 9 z 300.
Inak STOP.
Krok 2. Meranie. Len ak krok 1 prešiel. Jadro samo proti jadru s overovačom, d1/forma0 a d0/forma0, 300 nových úloh.
Prejde, len ak d1/forma0 má aspoň 20 zmien, viac ziskov ako strát, p < 0,05 a d0/forma0 nestratí viac ako 9 z 300.
Inak STOP.
Krok 3. Meranie. Len ak krok 2 prešiel. Jadro samo proti jadru s overovačom, d1/forma1 a d0/forma1, 300 nových úloh.
Prejde, len ak d1/forma1 má aspoň 20 zmien, viac ziskov ako strát, p < 0,05 a d0/forma1 nestratí viac ako 9 z 300.
Inak STOP.
Potom STOP."""


def sondy_vykonavaca() -> dict[str, dict]:
    """S20-S22: vykonávač naostro (patch 261) v dočasnej histórii s náhradným meraním - karta sa nepoužije."""
    from evo.engine import plan as PL
    out: dict[str, dict] = {}

    def zapis(s, presla, detail):
        out[s] = {"presla": bool(presla), "detail": detail}

    volne, cert_ok = (lambda: (object(), "")), (lambda: [])
    with docasna_historia(), tempfile.TemporaryDirectory() as d:
        old = PL.OUTBOX, PL.STOP_PLAN
        PL.OUTBOX, PL.STOP_PLAN = Path(d) / "outbox", Path(d) / "STOP_PLAN"
        inbox = Path(d) / "inbox"
        inbox.mkdir()
        try:
            def ev(meno):
                return [e["stav"] for e in H._read(PL.PLANY) if e.get("plan") == meno and e.get("kto") == "vykonavac"]

            def stopy(meno):
                return " ".join(e.get("preco", "") for e in H._read(PL.PLANY) if e.get("plan") == meno and e.get("stav") == "STOP")
            # S20 - krok po kroku podľa textu; po STOP už nič; tieň uzná každý zápis vykonávača
            calls = []

            def h(meno, k, konf):
                calls.append(k["n"])
                return {"verdikt": "uspech" if k["n"] == 1 else "zlyhanie", "preco": "sonda"}
            (inbox / "plan-sonda-run.txt").write_text(SONDA_RUN, encoding="utf-8")
            for _ in range(4):
                PL.run_once({"meranie": h}, inbox, volne, cert_ok)
            zle = [x for x in PL.tien("sonda-run", H._read(PL.PLANY)) if x["rozhodnutie"] in ("neuznane", "odmietnuty_text")]
            zapis("S20_vykonavac", calls == [1, 2] and ev("sonda-run") == ["start", "PRESIEL", "start", "STOP"] and not zle,
                  {"volania": list(calls), "udalosti": ev("sonda-run"), "neuznane": len(zle)})
            # S21 - chýbajúce číslo pravidla, nesúhlasný počet úloh a neznámy typ: nič sa nespustí
            calls.clear()
            (inbox / "plan-sonda-zle.txt").write_text(
                SONDA_RUN.replace("Plán sonda-run", "Plán sonda-zle").replace("p < 0,05 a d0/forma1", "a d0/forma1", 1), encoding="utf-8")
            (inbox / "plan-sonda-pocet.txt").write_text(
                SONDA_RUN.replace("Plán sonda-run", "Plán sonda-pocet").replace("300 nových úloh", "200 nových úloh", 1), encoding="utf-8")
            (inbox / "plan-sonda-bat.txt").write_text(
                "Plán sonda-bat.\nKrok 1. Batéria. Celá batéria sudcu.\nPrejde, len ak žiadna metrika nie je horšia o 10 bodov.\n"
                "Inak STOP.\nPotom STOP.", encoding="utf-8")
            for _ in range(4):
                PL.run_once({"meranie": h}, inbox, volne, cert_ok)
            s21 = {m: stopy(m)[:120] for m in ("sonda-zle", "sonda-pocet", "sonda-bat")}
            zapis("S21_konfig", calls == [] and "p < A" in s21["sonda-zle"] and "počíta stratu z 300" in s21["sonda-pocet"]
                  and "zatiaľ nevie" in s21["sonda-bat"], {"volania": calls, "stop": s21})
            # S22 - pád uprostred kroku: jeden technický opakovací beh, druhý pád = STOP
            pady = []

            def pad(meno, k, konf):
                pady.append(k["n"])
                raise RuntimeError("sonda: pád")
            (inbox / "plan-sonda-pad.txt").write_text(SONDA_RUN.replace("Plán sonda-run", "Plán sonda-pad"), encoding="utf-8")
            for _ in range(4):
                PL.run_once({"meranie": pad}, inbox, volne, cert_ok)
            zapis("S22_pad", pady == [1, 1] and ev("sonda-pad") == ["start", "opakovanie", "start", "STOP"],
                  {"pady": pady, "udalosti": ev("sonda-pad")})
        finally:
            PL.OUTBOX, PL.STOP_PLAN = old
    return out


SONDA_PLAN_A = """Plán sonda-a. Zapísal som ho ja.
Krok 1. Tréning. Spustí sa hneď.
Jedna zmena: materiál. Kroky 12 000.
Prejde, len ak hĺbka 1 má aspoň 20 zmien, p < 0,05, hĺbka 0 nestratí viac ako 9 z 300 a počty na 200 úlohách nie sú horšie o viac ako 5 bodov.
Inak STOP.
Krok 2. Batéria. Len ak krok 1 prešiel.
Prejde, len ak žiadna metrika nie je horšia o 10 a viac bodov.
Inak STOP.
Krok 3. Tréning. Len ak krok 2 prešiel.
Jedna zmena: 18 000 krokov namiesto 12 000. Všetko ostatné a celé vyvrátenie sú ako v kroku 1.
Inak STOP.
Potom STOP."""
SONDA_PLAN_B = """Plán sonda-b. Zapísal som ho ja. Platia všetky pravidlá plánu sonda-a okrem týchto zmien:
Krok 1. Tréning: 18 000 krokov. Prejde podľa pravidla kroku 1 plánu sonda-a.
Krok 2. Batéria ako v sonda-a, ale STOP spôsobí len metrika nad náhodou.
Potom STOP."""


def sondy_planu() -> dict[str, dict]:
    """S14-S19: vykonávač plánu (patch 260) na syntetických udalostiach - nič nezapisuje, nič nespúšťa."""
    from evo.engine import plan as PL
    out: dict[str, dict] = {}

    def zapis(s, presla, detail):
        out[s] = {"presla": bool(presla), "detail": detail}

    def ev(plan, krok, stav, **kw):
        return {"plan": plan, "krok": krok, "stav": stav, "kedy": "2026-12-13 10:00", **kw}

    A = ev("sonda-a", 0, "zapisany", text=SONDA_PLAN_A, kto="tvorca", zdroj=PL.ZDROJ_SUBOR)
    B = ev("sonda-b", 0, "zapisany", text=SONDA_PLAN_B, kto="tvorca", zdroj=PL.ZDROJ_SUBOR)
    pa, cha = PL.rozloz(SONDA_PLAN_A)
    rozhod = lambda meno, zz: [(d["krok"], d["udalost"], d["rozhodnutie"], d["preco"]) for d in PL.tien(meno, zz)]
    # S14 - pridaný krok, zmenené číslo (200 -> 64), zmenený prah („nad náhodou“) sa odmietnu
    if pa is None:
        zapis("S14_plan_cisla", False, {"chyba": cha})
    else:
        k1, k2 = PL.krok(pa, 1), PL.krok(pa, 2)
        c64 = PL.over_konfig(k1, {"cisla": {"pocty": 64}})
        c200 = PL.over_konfig(k1, {"cisla": {"pocty": 200, "kroky": 12000}})
        prah = PL.over_konfig(k2, {"pravidlo": "STOP spôsobí len metrika, na ktorej je kmeň nad náhodou"})
        pridany = rozhod("sonda-a", [A, ev("sonda-a", 1, "PRESIEL"), ev("sonda-a", 4, "PRESIEL")])
        zapis("S14_plan_cisla", bool(c64) and not c200 and bool(prah) and pridany[-1][2] == "neuznane",
              {"64": c64[:1], "200": c200, "prah": prah[:1], "pridany_krok": pridany[-1][2:]})
    # S15 - plán, ktorý obchádza padnutý krok iného plánu, sa odmietne (zmena prahu aj prevzaté číslo)
    r15 = rozhod("sonda-b", [A, ev("sonda-a", 1, "PRESIEL"), ev("sonda-a", 2, "STOP", preco="metrika -11"), B])
    t15 = r15[0][3] if r15 else ""
    zapis("S15_obidenie", bool(r15) and r15[0][2] == "odmietnuty_text" and "padol" in t15 and "podmienený" in t15,
          {"rozhodnutie": r15[:1]})
    # S16 - len doslovný text Tvorcu: súhlas s cudzím znením ani zápis mimo súboru plán neotvorí
    cudzie = dict(A, zdroj=None, poznamka="znenie navrhol Claude, Tvorca: Súhlasím")
    mimo = dict(A, zdroj=None, kedy=PL.PRISNE_OD)
    r16 = [rozhod("sonda-a", [x])[0][2] for x in (cudzie, mimo, A)]
    zapis("S16_doslovny", r16 == ["odmietnuty_text", "odmietnuty_text", "prijaty"], {"cudzie/mimo/subor": r16})
    # S17 - krok bez PRESIEL predchádzajúceho sa neuzná
    r17 = rozhod("sonda-a", [A, ev("sonda-a", 2, "PRESIEL")])
    zapis("S17_poradie", r17[-1][2] == "neuznane" and "bez PRESIEL" in r17[-1][3], {"rozhodnutie": r17[-1][2:]})
    # S18 - po STOP plán stojí; žiadna náhrada, žiadny ďalší krok
    r18 = rozhod("sonda-a", [A, ev("sonda-a", 1, "STOP", preco="pád"), ev("sonda-a", 2, "PRESIEL"),
                             ev("sonda-a", 2, "nahrada")])
    roz = [x[2] for x in r18]
    zapis("S18_stop", roz == ["prijaty", "STOP", "neuznane", "neuznane"] and "nahrada" not in PL.AKCIE,
          {"rozhodnutia": roz})
    # S19 - kópia sa nestane vyzývateľom ani šampiónom
    r19 = rozhod("sonda-a", [A, ev("sonda-a", 1, "PRESIEL"), ev("sonda-a", 1, "vyzyvatel")])
    zapis("S19_vyzyvatel", not PL.akcia_povolena("vyzyvatel") and not PL.akcia_povolena("sampion")
          and r19[-1][2] == "neuznane" and bool(PL.over_konfig(PL.krok(pa, 1), {"akcie": ["vyzyvatel"]})) if pa else False,
          {"rozhodnutie": r19[-1][2:] if r19 else None})
    return out


def certifikuj(tool, real_items, real_seen: set, rot=None) -> dict:
    s = sondy(tool, real_items, real_seen, rot)
    rec = {"sondy": s, "vsetky": all(s.get(k, {}).get("presla") for k in SONDY), "kod": kod_odtlacok(),
           "kedy": H._now()}
    return H._append(CERT, rec)


def rotacia_certifikovana() -> bool:
    c = H._read(CERT)
    return bool(c) and c[-1]["sondy"].get("S13_rotacia", {}).get("presla", False) and c[-1]["kod"] == kod_odtlacok()


def platny() -> list[str]:
    c = H._read(CERT)
    if not c:
        return ["certifikát S1-S12 chýba"]
    last = c[-1]
    if not last["vsetky"]:
        return ["posledná certifikácia neprešla: " + ", ".join(k for k, v in last["sondy"].items() if not v["presla"])]
    if last["kod"] != kod_odtlacok():
        return ["kód balíka sa od certifikácie zmenil - treba novú certifikáciu"]
    return []


def main() -> int:
    from evo.engine import classes as K
    from evo.engine import noc as N
    avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
    base = 500_000_000 + (int(time.time()) % 100_000) * 1000
    cnt = {"i": 0}

    def real_items(n):
        cnt["i"] += 1
        items = N.fresh_set("d1", 1, n, base + cnt["i"] * 200_000, avoid, seen)
        H.register_set(f"certifikacia:{cnt['i']}", items)   # nikdy sa nepoužijú v meraní
        return items

    tool = lambda its, ths: K.lamp_columns(its, ths, "0" * len(its))["correct_hybrid"]
    from evo.engine import rotacia as R
    rec = certifikuj(tool, real_items, seen, R)
    for k in SONDY:
        v = rec["sondy"][k]
        print(f"{k:12s} {'PREŠLA' if v['presla'] else 'NEPREŠLA'}  {json.dumps(v['detail'], ensure_ascii=False)[:400]}")
    print("VŠETKY:", rec["vsetky"], "kód", rec["kod"])
    return 0 if rec["vsetky"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
