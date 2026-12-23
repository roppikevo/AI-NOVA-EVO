"""Pripravené meradlá pre ďalšie body plánu (Tvorca 5.12 20:06) - NIČ Z TOHO NIE JE V PEČATI a nič sa tu nespúšťa na jadre.

1. detektor „točí sa“ - myslenie, ktoré stojí na mieste: to isté pravidlo znova, tautológia („ak P nesvieti, P nesvieti“),
   alebo viac viet o pravidle a žiadne „contradict“;
2. potvrdzovacia sada - 300 úloh d1 v neznámej forme (forma 1), len anglické, semienka od 10 000 000, jeden súbor s
   odtlačkom; nikdy úloha z014, lampových sád, materiálu bloku 240, batérie ani tréningu 170M. Jadro sa na ňu pred behom
   nepúšťa; spúšťa sa len vtedy, keď blok už prešiel na z014, a porovnáva sa s krokom 0 toho istého kmeňa. Druhá sada sa
   nelosuje.

    python -m evo.engine.sondy sada        # vytvorí súbor sady raz (existujúci sa neprepíše)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

RULE = re.compile(r"if\s+lamp\s+([A-Z])\s+is\s+(on|off),?\s+(?:then\s+)?lamp\s+([A-Z])\s+is\s+(on|off)", re.I)
SADA = Path("evo/director/potvrdzovacia-sada-d1.json")
SEED0 = 10_000_000
N = 300


def toci_sa(thought: str) -> dict:
    """{"toci_sa": bool, "opakovanie": .., "tautologia": .., "bez_uzavretia": ..} - stojí reťaz na mieste?"""
    rules = [(a.upper(), b.lower(), c.upper(), d.lower()) for a, b, c, d in RULE.findall(thought or "")]
    rep = len(rules) != len(set(rules))
    taut = any(a == c for a, _, c, _ in rules)
    open_ = len(rules) >= 3 and not re.search(r"contradict|protirečí", thought or "", re.I)
    return {"toci_sa": rep or taut or open_, "opakovanie": rep, "tautologia": taut, "bez_uzavretia": open_}


def _avoid() -> set:
    from evo.engine import classes as K, commit_run as C
    from evo.learning import skills
    out = K.lamp_prompts() | C.avoid_prompts()
    for f in ("evo/director/hlbka-sady-z014.json",):
        if Path(f).exists():
            for v in json.loads(Path(f).read_text(encoding="utf-8"))["sets"].values():
                for it in v:
                    out |= {it["prompt"], it.get("base_prompt") or it["prompt"]}
    m = Path("evo/director/blok240/material/material.jsonl")
    if m.exists():
        out |= {json.loads(l)["prompt"] for l in m.read_text(encoding="utf-8").splitlines() if l.strip()}
    out |= {skills.item("conflict", s, 0)["prompt"] for s in range(0, 813_610)}       # the 170M's own conflict tasks
    return out


def build(n: int = N, seed0: int = SEED0, avoid: set | None = None) -> dict:
    from evo.engine import abilities as A, classes as K
    from evo.learning import skills
    avoid = _avoid() if avoid is None else avoid
    out, i = [], 0
    while len(out) < n and i < 2_000_000:
        it = skills.item("conflict", seed0 + i, 1)
        i += 1
        if it["lang"] != "en" or it["prompt"] in avoid or (it.get("base_prompt") or "") in avoid:
            continue
        it = A.sentence_options(it)
        if it is not None and K.member("d1", K.feats(it)):
            out.append(it)
    fp = hashlib.sha256(json.dumps([it["prompt"] for it in out], ensure_ascii=False).encode()).hexdigest()[:16]
    return {"fingerprint": fp, "class": "d1", "form": 1, "seed0": seed0, "seeds_used": i, "n": len(out), "items": out,
            "rule": "jadro sa na sadu nepúšťa pred behom ani pri sonde po 200 a 500; len keď blok prešiel na z014; "
                    "porovnanie s krokom 0 toho istého kmeňa; z014 prejde a táto sada nie = blok neprešiel; druhá sada sa nelosuje"}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["sada"]:
        if SADA.exists():
            d = json.loads(SADA.read_text(encoding="utf-8"))
            print("sada už existuje - neprepisuje sa:", d["fingerprint"], d["n"])
            return 0
        d = build()
        SADA.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print("potvrdzovacia sada:", d["fingerprint"], "| úloh", d["n"], "| semienok", d["seeds_used"])
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
