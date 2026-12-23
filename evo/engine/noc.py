"""Nočný beh (Tvorca 6.12 20:37: „Môžeš všetko nechať noc aj deň. Pokiaľ prejdú testy môžeš použiť aj kartu. Informuj
ma, pokiaľ sa niečo zlepší alebo moc zhorší.“). Nič sa neučí, kmeň sa neprepisuje, nič sa nepečatí ani nevydáva.

Každú noc: kontrola (karta, pečate, kmeň), čerstvé sady z nových semienok (nikdy predtým videné), slučka samoopravy
(hľadanie začiatku, overovač mimo jadra) na hĺbke 1 a na triedach, ktoré kmeň drží (hĺbka 2 a 3), párovo proti
vlastnému mysleniu jadra; navrhovač prečíta prvé zlomy nesedených úloh. Výsledok do histórie a správa; príznak ALARM
pri veľkom zhoršení, príznak ZLEPŠENIE pri novom významnom zisku.

    python -m evo.engine.noc [--n 300] [--device cuda]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from evo.engine import samooprava as S

OUT = Path("evo/director/noc")
SEED_BASE = 11_000_000
CLASSES = [("d1", 1, 300), ("d1", 0, 150), ("d2", 1, 150), ("d3", 1, 150)]


def sign_one(up: int, down: int) -> float:
    n = up + down
    return 1.0 if n == 0 else sum(math.comb(n, k) for k in range(up, n + 1)) / 2 ** n


def night_index(history: list[dict]) -> int:
    return len(history)


def seen_hashes() -> set:
    """Patch 248: fingerprints of every item the loop has already solved (the night sets of nights 1 and 2 shared
    their seeds with the sets of 8.12, 12 000 000 and 13 000 000)."""
    if not S.PAMAT.exists():
        return set()
    return {json.loads(l)["uloha"] for l in S.PAMAT.read_text(encoding="utf-8").splitlines() if l.strip()}


def fresh_set(cls: str, fmt: int, n: int, seed0: int, avoid: set, seen: set | None = None) -> list[dict]:
    from evo.engine import abilities as A, classes as K
    from evo.learning import skills
    out, i, taken = [], 0, set()
    while len(out) < n and i < 2_000_000:
        it = skills.item("conflict", seed0 + i, fmt)
        i += 1
        if it["lang"] != "en" or it["prompt"] in avoid or (it.get("base_prompt") or "") in avoid:
            continue
        if seen and hashlib.sha256(it["prompt"].encode()).hexdigest()[:12] in seen:
            continue
        it = A.sentence_options(it)
        if it is not None and K.member(cls, K.feats(it)) and it["prompt"] not in taken:   # patch 254: bez duplicít
            out.append(it)
            taken.add(it["prompt"])
    return out


def avoid_all() -> set:
    from evo.engine import sondy
    out = sondy._avoid()
    for f in ("evo/director/potvrdzovacia-sada-d1.json",):
        if Path(f).exists():
            out |= {it["prompt"] for it in json.loads(Path(f).read_text(encoding="utf-8"))["items"]}
    return out


TRI = ("overovač prijal myslenie jadra", "začiatok opravil overovač", "nesedel žiadny začiatok")


def counts3(s: dict) -> dict:
    """Patch 255 (Tvorca 9.12): tri počty v každom zázname, aj keď je niektorý 0."""
    return {**{t: 0 for t in TRI}, "nesedel žiadny - z toho sa točí": 0, **s}


def judge(base: str, loop: str) -> dict:
    up = sum(a == "0" and b == "1" for a, b in zip(base, loop))
    down = sum(a == "1" and b == "0" for a, b in zip(base, loop))
    return {"jadro": base.count("1"), "s_overovacom": loop.count("1"), "up": up, "down": down,
            "p": round(sign_one(up, down), 6), "n": len(base)}


def flags(today: dict, history: list[dict]) -> list[str]:
    """ALARM: the loop's gain on depth 1 not significant, or the core alone lost more than 3 points against the first
    night; ZLEPŠENIE: a class where the loop's gain is significant for the first time."""
    out = []
    d1 = today["triedy"].get("d1/forma1")
    if d1 and not (d1["up"] > d1["down"] and d1["p"] < 0.05):
        out.append("ALARM: zisk slučky na d1/forma1 nie je významný")
    first = history[0]["triedy"] if history else {}
    for k, v in today["triedy"].items():
        if k in first and (first[k]["jadro"] / first[k]["n"] - v["jadro"] / v["n"]) > 0.03:
            out.append(f"ALARM: jadro samo na {k} kleslo o viac ako 3 body oproti prvej noci")
        seen = any(h["triedy"].get(k, {}).get("p", 1) < 0.05 and h["triedy"][k]["up"] > h["triedy"][k]["down"] for h in history)
        if v["up"] > v["down"] and v["p"] < 0.05 and not seen:
            out.append(f"ZLEPŠENIE: slučka na {k} prvýkrát významne pomohla ({v['jadro']} -> {v['s_overovacom']} z {v['n']})")
    if today.get("chyba"):
        out.append("ALARM: " + today["chyba"])
    return out


def parse_classes(spec: str) -> list[tuple[str, int, int]]:
    """Patch 249: "d1:1:300,d0:1:300" -> [("d1", 1, 300), ("d0", 1, 300)]."""
    out = []
    for part in [x for x in spec.split(",") if x.strip()]:
        c, f, n = part.strip().split(":")
        out.append((c, int(f), int(n)))
    return out


def overlap(items: list[dict], seen: set) -> int:
    """Patch 249: how many items the loop has already solved (must be 0 before a night is measured)."""
    return sum(hashlib.sha256(it["prompt"].encode()).hexdigest()[:12] in seen for it in items)


def run(n_scale: float = 1.0, device: str = "cuda", classes=None, seed_base=None) -> dict:
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    hist_f = OUT / "historia.jsonl"
    history = [json.loads(l) for l in hist_f.read_text(encoding="utf-8").splitlines()] if hist_f.exists() else []
    k = night_index(history)
    rec = {"date": time.strftime("%Y-%m-%d %H:%M"), "noc": k, "triedy": {}, "stavy": {}}
    rec["kmen"] = Path(S.TRUNK).stem   # patch 255: meno kmeňa v každom zázname
    if device == "cuda" and not torch.cuda.is_available():
        rec["chyba"] = "karta nie je dostupná - beh na procesore"; device = "cpu"
    from evo.engine import blok_run as B
    rec["pecate"] = {"240-3": B.FP_3, "240-4": B.FP_4}
    if not Path(S.TRUNK).exists():
        rec["chyba"] = "kmeň v kept/ chýba"; return rec
    think, model, tok = S._core_think(device)
    from evo.engine import classes as K
    from evo.learning import skills
    from evo.engine import historia as H
    avoid, seen = avoid_all(), seen_hashes() | H.seen_items()   # patch 252: aj register sád
    classes = classes or CLASSES
    base = SEED_BASE if seed_base is None else seed_base
    sets = [fresh_set(cls, fmt, int(n * n_scale), base + k * 1_000_000 + ci * 200_000, avoid, seen)
            for ci, (cls, fmt, n) in enumerate(classes)]
    bad = [overlap(s, seen) for s in sets]
    rec["semienka"] = base + k * 1_000_000
    rec["prienik_s_pamatou"] = bad
    if any(bad) or any(len(s) < int(n * n_scale) for s, (_, _, n) in zip(sets, classes)):
        rec["chyba"] = f"prienik s pamäťou slučky {bad} alebo neúplná sada - noc sa nemerala"
        with hist_f.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(rec["chyba"], flush=True)
        return rec
    # Patch 252 (vrstva 4 - História): žiadna úloha merania sa nesmie opakovať ani voči registru sád.
    from evo.engine import validacia as V
    H.seed_closed()
    hist_bad = [w for s_ in sets for w in H.guard_set(s_)]
    # Patch 253 (vrstva 2 - Validácia): nástroj (lampy) najprv na 20 vlastných ukážkach: kanárik >= 18, páka <= 2.
    counted = seen | {H.item_hash(it["prompt"]) for s_ in sets for it in s_}
    tool = lambda its, ths: K.lamp_columns(its, ths, "0" * len(its))["correct_hybrid"]
    rec["validacia"], vsets = {}, []
    for ci, (cls, fmt, n) in enumerate(classes):
        pool = fresh_set(cls, fmt, 60, base + k * 1_000_000 + 900_000 + ci * 20_000, avoid, counted)
        vit = [it for it in pool if V.usable(it)][:V.N]
        vsets.append(vit)
        counted |= {H.item_hash(it["prompt"]) for it in vit}
        rec["validacia"][f"{cls}/forma{fmt}"] = (V.check(tool, vit, V.gold, V.broken) if len(vit) == V.N
                                                  else {"platny": False, "preco": f"len {len(vit)} ukážok"})
    for (cls, fmt, _), vit in zip(classes, vsets):
        H.register_set(f"noc{k}:{cls}/forma{fmt}:validacia", vit)
    bad_tool = [kk for kk, v in rec["validacia"].items() if not v["platny"]]
    if hist_bad or bad_tool:
        rec["chyba"] = ("história: " + "; ".join(hist_bad) if hist_bad else "") + \
                       (f" nástroj neprešiel validáciou na {bad_tool} - počty neplatia, beh sa neopakuje" if bad_tool else "")
        with hist_f.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(rec["chyba"], flush=True)
        return rec
    for ci, ((cls, fmt, n), items) in enumerate(zip(classes, sets)):
        res = [S.solve(it, think) for it in items]
        own = [think(it, "") for it in items]
        def lamps(ths):
            ctx = [{**it, "prompt": it["prompt"] + "\n<think>" + t + "</think>", "sep": ""} for it, t in zip(items, ths)]
            picks = skills.score_options(model, tok, ctx, device, batch=8)
            corr = "".join(str(int(p == it["answer"])) for p, it in zip(picks, items))
            return K.lamp_columns(items, ths, corr)["correct_hybrid"]
        key = f"{cls}/forma{fmt}"
        rec["triedy"][key] = judge(lamps(own), lamps([r["myslenie"] for r in res]))
        rec["stavy"][key] = counts3(S.summary(res))   # patch 255: tri počty vždy
        for it, r in zip(items, res):
            S.remember(it, r, run=f"noc{k}:{key}")
        H.log_run(f"noc{k}:{key}", "noc", H.register_set(f"noc{k}:{key}", items), rec["triedy"][key],
                  poznamka=f"validácia {rec['validacia'][key]['kanarik']}/{rec['validacia'][key]['paka']}")
        print(key, rec["triedy"][key], rec["stavy"][key], flush=True)
    rec["priznaky"] = flags(rec, history)
    with hist_f.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    lines = [f"# NOVA noc {k} ({rec['date']})", "",
             f"Kmeň: {rec['kmen']} · semienko: {rec['semienka']} · prienik s už riešenými: {rec['prienik_s_pamatou']}",
             "", "| trieda | jadro samo | s overovačom | +/- | p | sedelo / opravil / nič (točí sa) |",
             "|---|---|---|---|---|---|"]
    for key, v in rec["triedy"].items():
        s = rec["stavy"][key]
        lines.append(f"| {key} | {v['jadro']}/{v['n']} | {v['s_overovacom']} | +{v['up']}/-{v['down']} | {v['p']} | "
                     f"{s.get('overovač prijal myslenie jadra', 0)} / {s.get('začiatok opravil overovač', 0)} / "
                     f"{s.get('nesedel žiadny začiatok', 0)} ({s.get('nesedel žiadny - z toho sa točí', 0)}) |")
    lines += ["", "Príznaky: " + ("; ".join(rec["priznaky"]) or "žiadne")]
    (OUT / f"sprava-{time.strftime('%Y-%m-%d')}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--classes", default="", help="patch 249: e.g. d1:1:300,d0:1:300")
    ap.add_argument("--seed-base", type=int, default=None)
    a = ap.parse_args(argv)
    run(a.scale, a.device, parse_classes(a.classes) or None, a.seed_base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
