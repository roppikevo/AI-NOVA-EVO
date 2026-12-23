"""Rotácia skúšok (patch 255, oprava 256; Tvorca 9.12.2026: „Nech sa to nezastavuje. Keď sa skúška nespustí, vezme ďalšiu zo
zoznamu.“). Nič sa neučí, kmeň sa neprepisuje, šampión sa nemení, STOP_TESTY sa nevytvára.

Zoznam sa točí stále, v tomto poradí:
  1. d1/forma1 s d0/forma1   (karta)
  2. d1/forma0 s d0/forma0   (karta)
  3. useknutie d2            (procesor)
d2/forma1, hĺbka 3, medzera záveru, halucinácia čísla a patch 247 v ňom nie sú.

Pravidlá (Tvorca 9.12):
  - rozhoduje len PRVÝ ČISTÝ záznam triedy; ďalšie kolá sa merajú, ale píšu sa ako „nerozhoduje“;
  - čistý = prienik s už riešenými úlohami 0, semienko, meno kmeňa, tri počty, platný nástroj, žiadna chyba;
  - prienik > 0 (alebo iný nečistý záznam) nerozhoduje a ide ďalšia položka, nič sa nezastavuje;
  - čistý neúspech triedu zavrie a zoznam ide ďalej; prázdna fronta neznamená čakanie;
  - karta obsadená -> položka na karte sa nespustí a ide ďalšia.

Patch 256 (Tvorca 9.12 ~19:20):
  - kontrola: hĺbka 0 nesmie stratiť viac ako 9 úloh z 300 („3 body“ sa nepoužijú);
  - useknutie d2: nad 50 % (a nástroj aspoň 18 z 20) je strop príčina; čistý záznam pod 25 % otázku zavrie;
    medzi 25 a 50 % sa veta nepíše a položka z rotácie vypadne (nie je zavretá); dlhé čítanie sa samo nezapne;
  - na karte beží vždy len jedna skúška (linka „karta“); useknutie ide na procesore popri nej (linka „cpu“).

    python -m evo.engine.rotacia            # jeden krok rotácie (cron cez noc-run.sh)
    python -m evo.engine.rotacia --stav     # prehľad
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

from evo.engine import historia as H

DIR = Path("evo/director/rotacia")
SEED_NOC = 20_000_000          # tá istá základňa ako doterajší nonstop (noc-run.sh)
SEED_USEK = 30_000_000         # useknutie d2 má vlastnú základňu
TRI = ("overovač prijal myslenie jadra", "začiatok opravil overovač", "nesedel žiadny začiatok")
TRI_USEK = ("sedí", "nesedí - useknuté stropom bez contradict", "nesedí - iné")

ZOZNAM = [
    {"id": "d1/forma1 + d0/forma1", "otazka": "trieda:d1/forma1", "druh": "noc", "karta": True,
     "classes": [("d1", 1, 300), ("d0", 1, 300)]},
    {"id": "d1/forma0 + d0/forma0", "otazka": "trieda:d1/forma0", "druh": "noc", "karta": True,
     "classes": [("d1", 0, 300), ("d0", 0, 300)]},
    {"id": "useknutie d2 (procesor)", "otazka": "d2-useknutie", "druh": "useknutie", "karta": False, "n": 300},
]
VYLUCENE = ("d2/forma1", "hlbka-3", "medzera-zaveru", "halucinacia-cisla", "druha-volba-247")

PRAVIDLO = {
    "noc": "úspech: na hlavnej triede >= 20 zmien, viac získaných ako stratených, jednostranne p < 0,05; "
           "kontrola: hĺbka 0 tej istej sady nestratí viac ako 9 úloh z 300 (patch 256)",
    "useknutie": "nad 50 % nesedených d2 useknutých stropom bez „contradict“ a nástroj >= 18/20: strop je príčina; "
                 "čistý záznam pod 25 %: zavreté; 25-50 %: veta sa nepíše, položka vypadne z rotácie (patch 256)",
}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------ stav otázok (register rozhodnutí histórie)

def stav_otazky(q: str, roz: list[dict] | None = None) -> str:
    """'otvorena' | 'rozhodnuta' | 'zavreta' | 'vypadla' (patch 256: 25-50 % pri useknutí - nie je zavretá, len sa
    netočí). Otvorenie Tvorcom všetko vynuluje."""
    st = "otvorena"
    for r in (H._read(H.ROZ) if roz is None else roz):
        if r.get("otazka") != q:
            continue
        if r.get("stav") == "otvorena" and r.get("kto") == "tvorca":
            st = "otvorena"
        elif r.get("stav") == "zavreta":
            st = "zavreta"
        elif r.get("stav") == "rozhodnuta" and st == "otvorena":
            st = "rozhodnuta"
        elif r.get("stav") == "vypadla" and st == "otvorena":
            st = "vypadla"
    return st


# ------------------------------------------------------------------ karta

def karta_obsadena() -> str:
    """Prázdny reťazec = karta voľná; inak dôvod."""
    try:
        if subprocess.run(["pgrep", "-f", r"evo\.engine\.(train_line|long_train)|evo\.learning\.package_train"],
                          capture_output=True).returncode == 0:
            return "karta trénuje"
    except OSError:
        pass
    g = Path("evo/director/GPU_RESERVED")
    if g.exists():
        try:
            os.kill(int(g.read_text().split()[0]), 0)
            return "karta rezervovaná (GPU_RESERVED)"
        except (OSError, ValueError, IndexError):
            pass
    try:
        import torch
        if not torch.cuda.is_available():
            return "karta nie je dostupná"
    except ImportError:
        return "torch chýba"
    return ""


# ------------------------------------------------------------------ čistota a verdikt

def _key(c) -> str:
    return f"{c[0]}/forma{c[1]}"


def necisty(rec: dict, pol: dict) -> list[str]:
    """Dôvody, prečo záznam nie je čistý (prázdny zoznam = čistý)."""
    out = []
    if rec.get("chyba"):
        out.append(str(rec["chyba"]))
    pr = rec.get("prienik_s_pamatou")
    if pr is None:
        out.append("chýba prienik")
    elif any(pr):
        out.append(f"prienik s už riešenými {pr}")
    if rec.get("semienka") is None:
        out.append("chýba semienko")
    if not rec.get("kmen"):
        out.append("chýba meno kmeňa")
    if pol["druh"] == "noc":
        for c in pol["classes"]:
            k = _key(c)
            if k not in rec.get("triedy", {}):
                out.append(f"chýba výsledok {k}")
            if any(t not in rec.get("stavy", {}).get(k, {}) for t in TRI):
                out.append(f"chýbajú tri počty {k}")
            if not rec.get("validacia", {}).get(k, {}).get("platny"):
                out.append(f"nástroj na {k} neplatný")
    else:
        if any(t not in rec.get("pocty", {}) for t in TRI_USEK):
            out.append("chýbajú tri počty")
        if not rec.get("validacia", {}).get("platny"):
            out.append("nástroj neplatný")
    return out


D0_MAX_STRATA = 9          # patch 256: úloh z 300 (Tvorca 9.12); „3 body“ sa nepoužijú


def verdikt(rec: dict, pol: dict) -> tuple[str, str]:
    """'uspech' | 'zlyhanie' | 'bez_vety' (useknutie 25-50 %: veta sa nepíše, položka vypadne)."""
    if pol["druh"] == "noc":
        h, k = rec["triedy"][_key(pol["classes"][0])], rec["triedy"][_key(pol["classes"][1])]
        zmien = h["up"] + h["down"]
        limit = D0_MAX_STRATA * k["n"] / 300
        ok = zmien >= 20 and h["up"] > h["down"] and h["p"] < 0.05 and k["down"] <= limit
        return ("uspech" if ok else "zlyhanie",
                f"+{h['up']}/-{h['down']} ({zmien} zmien) p={h['p']}; kontrola {_key(pol['classes'][1])} "
                f"stratila {k['down']} z {k['n']} (smie {limit:g})")
    p = rec["pocty"]
    nf = p[TRI_USEK[1]] + p[TRI_USEK[2]]
    podiel = p[TRI_USEK[1]] / nf if nf else 0.0
    nastroj = rec.get("validacia", {})
    why = f"useknuté bez contradict {p[TRI_USEK[1]]}/{nf} nesedených = {podiel:.1%}; nástroj {nastroj.get('kanarik')}/20"
    if podiel > 0.5 and nastroj.get("platny") and nastroj.get("kanarik", 0) >= 18:
        return "uspech", why
    if podiel < 0.25:
        return "zlyhanie", why
    return "bez_vety", why


# ------------------------------------------------------------------ behy

def run_noc(pol: dict) -> dict:
    from evo.engine import noc as N
    return N.run(1.0, "cuda", list(pol["classes"]), SEED_NOC)


def run_useknutie(pol: dict, kolo: int) -> dict:
    """Useknutie d2 na procesore: vlastné myslenie jadra na čerstvej sade d2/forma1 (nič sa neučí, slučka sa nespúšťa).
    Nástroj (počítadlo tokenov + „contradict“) sa najprv overí: kanárik = useknutý text bez záveru (musí uznať >= 18/20),
    páka = celé správne myslenie so záverom (smie uznať <= 2/20)."""
    from evo.engine import noc as N, samooprava as S, validacia as V
    n = int(pol.get("n", 300))
    seed = SEED_USEK + kolo * 1_000_000
    rec = {"date": _now(), "skuska": "d2-useknutie", "kmen": Path(S.TRUNK).stem, "semienka": seed, "zariadenie": "cpu"}
    think, model, tok = S._core_think("cpu")
    avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
    items = N.fresh_set("d2", 1, n, seed, avoid, seen)
    rec["prienik_s_pamatou"] = [N.overlap(items, seen)]
    if len(items) < n:
        rec["chyba"] = f"neúplná sada ({len(items)}/{n})"
        return rec
    bad = H.guard_set(items)
    if bad:
        rec["chyba"] = "história: " + "; ".join(bad)
        return rec

    def cut(it):
        g = V.gold(it).replace("; so these contradict.", ";")
        x = g
        while len(tok.encode(x)) < S.CAP:
            x += " " + g
        return tok.decode(tok.encode(x)[:S.CAP], skip_special=True)

    def tool(its, ths):
        return "".join("1" if len(tok.encode(t or "")) >= S.CAP - 2 and not re.search("contradict", t or "", re.I)
                       else "0" for t in ths)

    counted = seen | {H.item_hash(it["prompt"]) for it in items}
    pool = N.fresh_set("d2", 1, 60, seed + 900_000, avoid, counted)
    vit = [it for it in pool if V.usable(it)][:V.N]
    rec["validacia"] = (V.check(tool, vit, cut, V.gold) if len(vit) == V.N
                        else {"platny": False, "preco": f"len {len(vit)} ukážok"})
    H.register_set(f"rot{kolo}:d2-useknutie:validacia", vit)
    if not rec["validacia"]["platny"]:
        rec["chyba"] = "nástroj neprešiel validáciou - počty neplatia"
        return rec
    rows = []
    for it in items:
        th = think(it, "")
        rows.append({"tokeny": len(tok.encode(th)), "strop": len(tok.encode(th)) >= S.CAP - 2,
                     "contradict": bool(re.search("contradict", th, re.I)), "fits": S.fits(it, th)})
    nf = [r for r in rows if not r["fits"]]
    cut_n = sum(r["strop"] and not r["contradict"] for r in nf)
    rec["pocty"] = {TRI_USEK[0]: len(rows) - len(nf), TRI_USEK[1]: cut_n, TRI_USEK[2]: len(nf) - cut_n}
    rec["median_tokeny"] = statistics.median(r["tokeny"] for r in rows)
    H.log_run(f"rot{kolo}:d2-useknutie", "rotacia", H.register_set(f"rot{kolo}:d2-useknutie", items), rec["pocty"])
    return rec


# ------------------------------------------------------------------ jeden krok

LINKY = ("karta", "cpu")      # patch 256: na karte jedna skúška, useknutie na procesore popri nej


def _polozky(linka: str) -> list[int]:
    return [i for i, p in enumerate(ZOZNAM) if p["karta"] == (linka == "karta")]


def _load(linka: str = "karta") -> dict:
    f = DIR / f"stav-{linka}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"pozicia": 0, "kolo": 0}


def _save(st: dict, linka: str = "karta") -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"stav-{linka}.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")


def _stamp(linka: str) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"posledny-{linka}").write_text(_now(), encoding="utf-8")


def _zapis(z: dict) -> dict:
    DIR.mkdir(parents=True, exist_ok=True)
    with (DIR / "zaznamy.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(z, ensure_ascii=False) + "\n")
    _sprava(z)
    return z


def _sprava(z: dict) -> None:
    f = DIR / f"sprava-{time.strftime('%Y-%m-%d')}.md"
    if not z.get("spustena", True):
        line = f"- {z['kedy']} · {z.get('polozka')}: nespustená ({z['dovod']}) - ide ďalšia\n"
    else:
        head = "ROZHODUJE" if z["zaznam"] == "rozhoduje" else "nerozhoduje"
        line = (f"\n## {z['kedy']} · {z.get('linka', '')} kolo {z['kolo']} · {z['polozka']} — {head}"
                + (f": {z['verdikt']}" if z.get("verdikt") else "") + (f" ({z['dovod']})" if z.get("dovod") else "") + "\n"
                f"- kmeň: {z.get('kmen')} · semienko: {z.get('semienka')} · prienik s už riešenými: {z.get('prienik')}\n"
                f"- tri počty: {json.dumps(z.get('tri_pocty'), ensure_ascii=False)}\n"
                f"- výsledok: {json.dumps(z.get('vysledok'), ensure_ascii=False)}\n")
    with f.open("a", encoding="utf-8") as fh:
        fh.write(line)


def krok(linka: str = "karta", runners: dict | None = None, busy: str | None = None) -> dict:
    runners = runners or {"noc": run_noc, "useknutie": run_useknutie}
    st = _load(linka)
    mine = _polozky(linka)
    order = [mine[(st["pozicia"] + i) % len(mine)] for i in range(len(mine))]
    stavy = {i: stav_otazky(ZOZNAM[i]["otazka"]) for i in order}
    otvorene = [i for i in order if stavy[i] not in ("zavreta", "vypadla")]
    if not otvorene and linka == "karta":          # prázdna fronta neznamená čakanie (vypadnutá sa netočí)
        otvorene = [i for i in order if stavy[i] != "vypadla"]
    busy = (karta_obsadena() if busy is None else busy) if linka == "karta" else ""
    if not otvorene or busy:
        z = _zapis({"kedy": _now(), "linka": linka, "polozka": ", ".join(ZOZNAM[i]["id"] for i in order),
                    "spustena": False, "dovod": busy or "na tejto linke nie je čo spustiť"})
        _stamp(linka)
        return z
    chosen = otvorene[0]
    pol, kolo = ZOZNAM[chosen], st["kolo"]
    st["pozicia"], st["kolo"] = (mine.index(chosen) + 1) % len(mine), kolo + 1
    _save(st, linka)                               # aj pri páde ide nabudúce ďalšia položka
    try:
        rec = runners[pol["druh"]](pol) if pol["druh"] == "noc" else runners[pol["druh"]](pol, kolo)
    except Exception as e:                         # skúška sa nespustila -> zápis, ďalšia nabudúce
        rec = {"chyba": f"{type(e).__name__}: {e}"}
    preco = necisty(rec, pol)
    so = stav_otazky(pol["otazka"])
    z = {"kedy": _now(), "linka": linka, "kolo": kolo, "polozka": pol["id"], "otazka": pol["otazka"], "spustena": True,
         "kmen": rec.get("kmen"), "semienka": rec.get("semienka"), "prienik": rec.get("prienik_s_pamatou"),
         "tri_pocty": rec.get("stavy") if pol["druh"] == "noc" else rec.get("pocty"),
         "vysledok": rec.get("triedy") if pol["druh"] == "noc" else {"pocty": rec.get("pocty"),
                                                                        "median_tokeny": rec.get("median_tokeny"),
                                                                        "nastroj": rec.get("validacia")},
         "noc": rec.get("noc"), "pravidlo": PRAVIDLO[pol["druh"]]}
    if preco:
        z.update(zaznam="nerozhoduje", dovod="; ".join(preco))
    elif so != "otvorena":
        v, why = verdikt(rec, pol)
        z.update(zaznam="nerozhoduje", dovod=f"otázka už {so}; {why}")
    else:
        v, why = verdikt(rec, pol)
        if v == "bez_vety":
            z.update(zaznam="rozhoduje", verdikt=None, dovod=f"{why} - medzi 25 a 50 %: veta sa nepíše, položka vypadla z rotácie")
            novy = "vypadla"
        else:
            z.update(zaznam="rozhoduje", verdikt=("strop je príčina" if pol["druh"] == "useknutie" and v == "uspech" else v),
                     dovod=why)
            novy = "rozhodnuta" if v == "uspech" else "zavreta"
        H._append(H.ROZ, {"otazka": pol["otazka"], "stav": novy, "kto": "dohlad",
                          "preco": f"rotácia {linka} kolo {kolo}, prvý čistý záznam: {z.get('verdikt') or 'bez vety'} - {why}",
                          "kedy": _now()})
    out = _zapis(z)
    _stamp(linka)
    return out


def prehlad() -> dict:
    return {"linky": {l: _load(l) for l in LINKY}, "pravidla": PRAVIDLO,
            "polozky": {p["id"]: stav_otazky(p["otazka"]) for p in ZOZNAM}}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stav", action="store_true")
    ap.add_argument("--linka", choices=LINKY, default="karta")
    a = ap.parse_args(argv)
    if a.stav:
        print(json.dumps(prehlad(), ensure_ascii=False, indent=1))
        return 0
    print(json.dumps(krok(a.linka), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
