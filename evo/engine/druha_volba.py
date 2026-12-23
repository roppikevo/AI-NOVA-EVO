"""Krok 2 (Tvorca 8.12 05:48): druhá voľba čísla záveru. NIE JE TO TRÉNING.

Kmeň 170M zmrazený, beží na procesore, blok 240 sa nenačíta, šampión sa nemení. Druhá voľba sa skúša len pri úlohách, kde
overovač neprijal nič; už prijaté úlohy sa nemenia. Párovo lampy slučky s druhou voľbou proti slučke bez nej.

    python -m evo.engine.druha_volba z014     # kontrola implementácie (nerozhoduje)
    python -m evo.engine.druha_volba nova     # rozhodujúca nová sada d1/forma1 + kontrola hĺbky 0 d0/forma1
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

from evo.engine import noc as N
from evo.engine import samooprava as S

OUT = Path("evo/director/samooprava")
D1_SEED, D0_SEED, N_ITEMS = 12_000_000, 12_400_000, 300
NONE = "nesedel žiadny začiatok"


def h(it: dict) -> str:
    return hashlib.sha256(it["prompt"].encode()).hexdigest()[:12]


def seen_hashes() -> set:
    if not S.PAMAT.exists():
        return set()
    return {json.loads(l)["uloha"] for l in S.PAMAT.read_text(encoding="utf-8").splitlines() if l.strip()}


def fresh(cls: str, fmt: int, n: int, seed0: int) -> list[dict]:
    seen = seen_hashes()
    return [it for it in N.fresh_set(cls, fmt, n * 2, seed0, N.avoid_all()) if h(it) not in seen][:n]


def compare(items: list[dict], think, model, tok, device: str = "cpu", run: str = "") -> dict:
    from evo.engine import classes as K
    from evo.learning import skills
    base = [S.solve(it, think) for it in items]
    withv = [(S.second_pass(it, think.second) or r) if r["stav"] == NONE else r for it, r in zip(items, base)]

    def lamps(ths):
        ctx = [{**it, "prompt": it["prompt"] + "\n<think>" + t + "</think>", "sep": ""} for it, t in zip(items, ths)]
        picks = skills.score_options(model, tok, ctx, device, batch=8)
        corr = "".join(str(int(p == it["answer"])) for p, it in zip(picks, items))
        return K.lamp_columns(items, ths, corr)["correct_hybrid"]

    j = N.judge(lamps([r["myslenie"] for r in base]), lamps([r["myslenie"] for r in withv]))
    accepted = [i for i, r in enumerate(base) if r["stav"] != NONE]
    for it, r in zip(items, withv):
        S.remember(it, r, run=run)
    return {"run": run, "n": len(items), "bez_druhej": S.summary(base), "s_druhou": S.summary(withv),
            "nove_prijate": sum(r["stav"] == "druhá voľba čísla záveru" for r in withv),
            "prijate_nezmenene": f"{sum(base[i]['myslenie'] == withv[i]['myslenie'] for i in accepted)}/{len(accepted)}",
            "lampy": {"bez_druhej": j["jadro"], "s_druhou": j["s_overovacom"], "ziskane": j["up"], "stratene": j["down"], "p": j["p"]}}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    think, model, tok = S._core_think("cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    if argv[0] == "z014":
        items = json.loads(Path("evo/director/hlbka-sady-z014.json").read_text(encoding="utf-8"))["sets"]["d1/forma1"]
        res["z014:d1/forma1"] = compare(items, think, model, tok, run="krok2-z014:d1/forma1")
    else:
        d1 = fresh("d1", 1, N_ITEMS, D1_SEED)
        d0 = fresh("d0", 1, N_ITEMS, D0_SEED)
        res["nova:d1/forma1"] = compare(d1, think, model, tok, run="krok2-nova:d1/forma1")
        res["nova:d0/forma1"] = compare(d0, think, model, tok, run="krok2-nova:d0/forma1")
    (OUT / f"krok2-{argv[0]}-{time.strftime('%Y%m%d-%H%M')}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
