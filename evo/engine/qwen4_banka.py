"""Zásobáreň hypotéz učiteľa Qwen4 (patch 281). Beží MIMO cyklu, keď cyklus stojí (STOP_OBNOVA) a Qwen4 má kartu aj pamäť.

Tvorca 17.12.2026 07:52: „Navrhujem zasobaren a vyhradit mu pamet aj kartu. Navrhujem 50 hypotez. A tie sa dostanu do
ucenia. Treba zapojit aj logiku matematiku aprogramovanie.“; voľba „20 logika / 15 mat. / 15 prog.“.

    python -m evo.engine.qwen4_banka --diag        # jadro (aktuálny základ) na úlohách podľa typov - slabiny pre učiteľa
    python -m evo.engine.qwen4_banka --hypotezy    # Qwen4 navrhne 20 + 15 + 15 hypotéz (šablóna, overené polia)
    python -m evo.engine.qwen4_banka --material    # Qwen4 napíše riešenia, overovač ich prefiltruje, zápis materiálu

Postup na každú hypotézu: slabina -> príčina -> zmena (materiál a recept v povolených medziach) -> očakávanie -> čo ju
vyvráti. Riešenia učiteľa sa prijmú len vtedy, keď sedí odpoveď, každý medzivýpočet a dĺžka myslenia jadra (CAP);
pri logike rozhoduje ten istý overovač reťazí ako pri H5/H6 (samooprava.fits). Všetky použité úlohy sa zapíšu do
registra sád, takže sa nikdy neobjavia v meraní. Pomoc učiteľa je označená (source qwen4-ucitel).
"""
from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evo.engine import historia as H
from evo.engine import oblasti as OB

URL = "http://127.0.0.1:8082"
MODEL = "Qwen4-35B-A3B"
BANKA = Path("data/recipes/qwen4-banka")
LOG = Path.home() / "nova-agent/outbox/job-2340-qwen4-banka.log"
POCTY = {"logika": 20, "mat": 15, "prog": 15}
PREFIX = {"logika": "Q4-L", "mat": "Q4-M", "prog": "Q4-P"}
STEPS, LRS, RANKS = (6000, 12000), (3e-5, 5e-5, 1e-4), (8, 16)
N_MIN, N_MAX = 200, 600
LOGIKA_TYPY = ("pravidla=2", "pravidla=3", "pravidla=4", "pravidla=5", "zmeny=0", "zmeny=1", "zmeny=2",
               "zaciatok=on", "zaciatok=off")
FORMY = {"logika": (0, 1), "mat": tuple(OB.TVARY), "prog": tuple(OB.TVARY)}
PARALELNE = 4


def log(*a) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a) + "\n")


def ask(messages: list[dict], max_tokens: int = 400, temperature: float = 0.3, timeout: float = 600) -> str:
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode("utf-8")
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return (m.get("content") or "").strip()


def zaklad() -> str:
    return json.loads(Path("evo/director/obnova/stav.json").read_text(encoding="utf-8"))["zaklad"]


# ------------------------------------------------------------------------------------------------------- úlohy

def logika_vlastnosti(it: dict) -> dict:
    from evo.engine import classes as K
    f = K.feats(it)
    return {"pravidla": len(it["struct"]["rules"]), "zmeny": min(int(f.get("flips") or 0), 2), "zaciatok": f.get("start")}


def sedi_typ(oblast: str, it: dict, typy: list[str]) -> bool:
    if not typy:
        return True
    if oblast != "logika":
        return it["feat"]["typ"] in typy
    v = logika_vlastnosti(it)
    return any(str(v.get(t.split("=")[0])) == t.split("=")[1] for t in typy)


def ulohy(oblast: str, typy: list[str], formy: list[int], n: int, seed0: int, avoid: set, seen: set) -> list[dict]:
    from evo.engine import abilities as A
    from evo.engine import classes as K
    from evo.learning import skills
    out, taken, i = [], set(), 0
    while len(out) < n and i < 400 * n:
        fmt = formy[i % len(formy)]
        i += 1
        if oblast == "logika":
            it = skills.item("conflict", seed0 + i, fmt)
            if it["lang"] != "en" or it["prompt"] in avoid:
                continue
            it = A.sentence_options(it)
            if it is None or not K.member("d2", K.feats(it)):
                continue
        else:
            typ = None
            if typy:
                typ = random.Random(seed0 + i).choice([t for t in typy if t in OB.TYPY[oblast]] or list(OB.TYPY[oblast]))
            it = OB.item(oblast, seed0 + i, fmt, typ)
            if not OB.over(it):
                continue
        if it["prompt"] in taken or H.item_hash(it["prompt"]) in seen or (it.get("base_prompt") or "") in avoid:
            continue
        if not sedi_typ(oblast, it, typy):
            continue
        out.append(it)
        taken.add(it["prompt"])
    return out


# --------------------------------------------------------------------------------------------------- diagnostika

def diag(n_typ: int = 40) -> dict:
    """Jadro samo podľa typov úloh (slabiny pre učiteľa). Úlohy sa zapíšu do registra - v meraní sa nepoužijú."""
    from evo.engine import noc as N
    from evo.engine import obnova as O
    z = zaklad()
    avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
    out = {"zaklad": z, "kedy": time.strftime("%Y-%m-%d %H:%M")}
    for oblast in ("mat", "prog"):
        out[oblast] = {}
        for typ in OB.TYPY[oblast]:
            items = []
            for fmt in (0, 1):
                items += ulohy(oblast, [typ], [fmt], n_typ, 31_000_000 + (int(H.fp([oblast, typ, fmt]), 16) % 100_000) * 100, avoid, seen)
            b = O.lampy(z, items, "cuda")
            H.register_set(f"qwen4-banka:diag:{oblast}:{typ}", items)
            out[oblast][typ] = {"forma0": [b[:n_typ].count("1"), n_typ], "forma1": [b[n_typ:].count("1"), len(items) - n_typ]}
            log("diag", oblast, typ, out[oblast][typ])
    items = ulohy("logika", [], [0, 1], 300, 32_000_000, avoid, seen)
    b = O.lampy(z, items, "cuda")
    H.register_set("qwen4-banka:diag:logika", items)
    stat: dict = {}
    for it, x in zip(items, b):
        for k, v in logika_vlastnosti(it).items():
            s = stat.setdefault(f"{k}={v}", [0, 0])
            s[0] += int(x == "1")
            s[1] += 1
    out["logika"] = {**stat, "spolu": [b.count("1"), len(b)]}
    log("diag logika", out["logika"])
    BANKA.mkdir(parents=True, exist_ok=True)
    (BANKA / "diag.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------------------------------- hypotézy

POPIS_OBLASTI = {
    "logika": "depth-2 contradiction tasks: rules 'If lamp X is on, lamp Y is off' and 4 observations; the core must find "
              "the two observations that cannot both be true by chaining two rules. Task features: pravidla (number of "
              "rules 2-5), zmeny (on/off flips along the chain 0-2), zaciatok (state of the starting lamp on/off).",
    "mat": "integer arithmetic multiple choice: vyraz (a op b op c with precedence), postupnost (next term of an arithmetic "
           "or geometric sequence), rovnica (x + a = b, a * x = b), zvysok (remainder of a division).",
    "prog": "reading short Python programs and choosing what they print: premenne (assignments), cyklus (for loop with "
            "a condition), podmienka (if/elif/else), zoznam (list operations), while (while loop), funkcia (function "
            "call), retazec (string count/len), vnoreny (nested loops).",
}


def _schema(oblast: str) -> str:
    typy = LOGIKA_TYPY if oblast == "logika" else OB.TYPY[oblast]
    return (f'{{"slabina": "which weakness (use the measured numbers)", "pricina": "likely cause", '
            f'"zmena": "what the training changes, one sentence", "ocakava": "expected measurable effect", '
            f'"vyvrati": "what result refutes it", "typy": [subset of {list(typy)} to emphasize], '
            f'"formy": [subset of {list(FORMY[oblast])} - question wordings, 0 plain, 1 \\"Question: .. Answer:\\", '
            f'others are rewordings], "styl": "kratky" or "podrobny", "n": integer {N_MIN}-{N_MAX} (worked examples), '
            f'"steps": one of {list(STEPS)}, "lr": one of {list(LRS)}, "rank": one of {list(RANKS)}}}')


def platna(oblast: str, h: dict) -> list[str]:
    zle = []
    for k in ("slabina", "pricina", "zmena", "ocakava", "vyvrati"):
        if not isinstance(h.get(k), str) or len(h[k].strip()) < 8:
            zle.append(f"chýba {k}")
    typy = LOGIKA_TYPY if oblast == "logika" else OB.TYPY[oblast]
    if not isinstance(h.get("typy"), list) or not h["typy"] or any(t not in typy for t in h["typy"]):
        zle.append("typy")
    if not isinstance(h.get("formy"), list) or not h["formy"] or any(f not in FORMY[oblast] for f in h["formy"]):
        zle.append("formy")
    if h.get("styl") not in ("kratky", "podrobny"):
        zle.append("styl")
    if not isinstance(h.get("n"), int) or not N_MIN <= h["n"] <= N_MAX:
        zle.append("n")
    if h.get("steps") not in STEPS or h.get("lr") not in LRS or h.get("rank") not in RANKS:
        zle.append("recept")
    return zle


def podpis(h: dict) -> tuple:
    return (tuple(sorted(h["typy"])), tuple(sorted(h["formy"])), h["styl"], h["n"] // 100, h["steps"], h["lr"], h["rank"])


def _json_pole(text: str) -> list:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        x = json.loads(m.group(0))
        return x if isinstance(x, list) else []
    except json.JSONDecodeError:
        return []


def navrhni(oblast: str, pocet: int, dg: dict, ask_fn=ask, pokusov: int = 30) -> list[dict]:
    hotove: list[dict] = []
    for p in range(pokusov):
        if len(hotove) >= pocet:
            break
        chce = min(5, pocet - len(hotove))
        uz = [{k: h[k] for k in ("typy", "formy", "styl", "n", "steps", "lr", "rank")} for h in hotove]
        msg = [{"role": "system", "content": "You design training experiments for a small 170M language model called NOVA. "
                "Every proposal must be a testable hypothesis grounded in the measured numbers. Answer with a JSON array "
                "only, no prose, no markdown."},
               {"role": "user", "content":
                f"Area: {POPIS_OBLASTI[oblast]}\n"
                f"Measured accuracy of the core on this area (right, total) per task type and question form:\n"
                f"{json.dumps(dg.get(oblast), ensure_ascii=False)}\n"
                f"The training of one hypothesis: a low-rank package trained on worked examples you will write "
                f"(reasoning + answer), mixed with the core's own verified chains and replay. Judged on 600 new tasks: "
                f"at least 20 changes, more gains than losses, p < 0.05, no forgetting elsewhere.\n"
                f"Already proposed (do not repeat the same combination): {json.dumps(uz)}\n"
                f"Propose {chce} DIFFERENT hypotheses. Each object exactly: {_schema(oblast)}"}]
        try:
            odp = ask_fn(msg, max_tokens=2500, temperature=0.7)
        except Exception as e:
            log("hypotezy", oblast, "chyba", type(e).__name__, e)
            time.sleep(10)
            continue
        for h in _json_pole(odp):
            if not isinstance(h, dict):
                continue
            zle = platna(oblast, h)
            if zle:
                log("hypotezy", oblast, "odmietnutá", zle)
                continue
            if podpis(h) in {podpis(x) for x in hotove}:
                log("hypotezy", oblast, "duplicita")
                continue
            hotove.append(h)
            if len(hotove) >= pocet:
                break
        log("hypotezy", oblast, f"{len(hotove)}/{pocet}")
    return hotove


# ------------------------------------------------------------------------------------------------------- materiál

ARIT = re.compile(r"(-?\d+)\s*([+\-*%])\s*(-?\d+)\s*=\s*(-?\d+)")


def aritmetika_sedi(text: str) -> bool:
    for a, op, b, c in ARIT.findall(text):
        a, b, c = int(a), int(b), int(c)
        r = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else (a % b if b else None)
        if r != c:
            return False
    return True


def _prompt_riesenia(oblast: str, it: dict, styl: str, vzory: list[dict]) -> list[dict]:
    dlzka = "at most 25 words" if styl == "kratky" else "at most 45 words, naming the rule or step you use"
    if oblast == "logika":
        ukazky = "\n\n".join(f"Task: {v['prompt']}\nREASONING: {v['chain']}\nANSWER: {v['answer']}" for v in vzory[:3])
        sys_ = ("You write the reasoning of a small model in its fixed style. Copy the style of the examples exactly: start "
                "with the observation that starts the chain '(k) lamp X is on;', then 'by the rule if lamp X is on, lamp Y "
                "is off, so lamp Y is off;' for each rule, then the contradicted observation '(j) lamp Y is on - they "
                "contradict.' Use only rules and observations from the task.")
        user = f"{ukazky}\n\nTask: {it['base_prompt'] if it.get('base_prompt') else it['prompt']}\nOptions: " + \
               " | ".join(it["options"]) + "\nREASONING:"
    else:
        sys_ = ("You are a careful teacher writing a worked solution for a small model. Write the reasoning as ONE line "
                f"of plain English, {dlzka}, with every intermediate result written as 'a op b = c' (e.g. '8 * 11 = 88; "
                "88 - 80 = 8'). No markdown, no code blocks. Then a new line 'ANSWER: ' and exactly one of the options.")
        user = f"{it.get('base_prompt') or it['prompt']}\nOptions: " + " | ".join(it["options"]) + "\nREASONING:"
    return [{"role": "system", "content": sys_}, {"role": "user", "content": user}]


def rozober(text: str) -> tuple[str, str] | None:
    t = text.replace("REASONING:", "").strip()
    m = re.search(r"ANSWER:\s*(.+)", t)
    if not m:
        return None
    chain = " ".join(t[:m.start()].split())
    ans = m.group(1).strip().splitlines()[0].strip().strip(".").strip()
    return (chain, ans) if chain else None


def over_riesenie(oblast: str, it: dict, chain: str, ans: str, dlzka_tok) -> str | None:
    """None = prijaté, inak dôvod odmietnutia."""
    from evo.engine import samooprava as S
    spravna = it["options"][it["answer"]]
    if ans.lower() != spravna.lower():
        return "odpoveď"
    if dlzka_tok(chain) > S.CAP - 2:
        return "dĺžka"
    if "<" in chain or "`" in chain:
        return "znaky"
    if oblast == "logika":
        return None if S.fits(it, chain) else "overovač reťaze"
    if not aritmetika_sedi(chain):
        return "medzivýpočet"
    if spravna not in re.findall(r"-?\d+", chain):
        return "výsledok v myslení"
    return None


def vzory_logiky() -> list[dict]:
    out = []
    for f in sorted(Path("data/recipes").glob("obnova-*-retaze-d2/material.jsonl"))[-1:]:
        for l in f.read_text(encoding="utf-8").splitlines()[:50]:
            r = json.loads(l)
            ch = r["text"].split("<think>")[1].split("</think>")
            out.append({"prompt": r["prompt"], "chain": ch[0], "answer": ch[1]})
    return out[:3]


def material_hypotezy(oblast: str, h: dict, hid: str, pool: dict, avoid: set, seen: set, ask_fn=ask, dlzka_tok=len,
                      vzory=None, limit_s: float = 3600) -> list[dict]:
    """Riešenia učiteľa pre hypotézu. `pool`: (prompt, styl) -> už prijatý riadok (zdieľa sa medzi hypotézami)."""
    hotove = [r for (p, s), r in pool.items() if s == h["styl"] and r["oblast"] == oblast and sedi_typ(oblast, r["_it"], h["typy"])
              and r["_it"]["fmt"] in h["formy"]][:h["n"]]
    t0, kolo, odm = time.time(), 0, {}
    while len(hotove) < h["n"] and time.time() - t0 < limit_s and kolo < 12:
        treba = h["n"] - len(hotove)
        seed0 = 40_000_000 + (int(H.fp([hid, kolo]), 16) % 10_000) * 100_000
        kandidati = ulohy(oblast, h["typy"], h["formy"], int(treba * 1.4) + 8, seed0, avoid, seen)
        kandidati = [it for it in kandidati if (it["prompt"], h["styl"]) not in pool]
        kolo += 1

        def jedna(it):
            try:
                r = rozober(ask_fn(_prompt_riesenia(oblast, it, h["styl"], vzory or []), max_tokens=220, temperature=0.2))
            except Exception as e:
                return it, None, f"chyba {type(e).__name__}"
            if r is None:
                return it, None, "tvar"
            why = over_riesenie(oblast, it, r[0], r[1], dlzka_tok)
            return it, (r if why is None else None), why

        with ThreadPoolExecutor(PARALELNE) as ex:
            for it, r, why in ex.map(jedna, kandidati):
                seen.add(H.item_hash(it["prompt"]))
                if r is None:
                    odm[why] = odm.get(why, 0) + 1
                    continue
                riadok = {"lang": it["lang"], "prompt": it["prompt"], "text": "<think>" + r[0] + "</think>" + it["options"][it["answer"]],
                          "source": "qwen4-ucitel", "ucitel": MODEL, "topic": "conflict" if oblast == "logika" else oblast,
                          "trieda": f"{'d2' if oblast == 'logika' else oblast}/forma{it['fmt']}", "oblast": oblast,
                          "styl": h["styl"], "_it": it}
                pool[(it["prompt"], h["styl"])] = riadok
                if len(hotove) < h["n"]:
                    hotove.append(riadok)
        log("material", hid, f"{len(hotove)}/{h['n']}", "odmietnuté", odm)
    return hotove


def zapis_banku(hypotezy: list[dict], materialy: dict[str, list[dict]]) -> list[dict]:
    out = []
    for h in hypotezy:
        d = BANKA / h["id"]
        d.mkdir(parents=True, exist_ok=True)
        rows = materialy.get(h["id"], [])
        with (d / "material.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
        H.register_set(f"qwen4-banka:{h['id']}", [r["_it"] for r in rows])
        out.append({"id": h["id"], "zmena": "material", "qwen4": True, "oblast": h["oblast"], "ucitel": MODEL,
                    "steps": h["steps"], "lr": h["lr"], "rank": h["rank"], "material": str(d), "n_material": len(rows),
                    "popis": f"učiteľ Qwen4: {h['zmena']} | typy {h['typy']} | formy {h['formy']} | štýl {h['styl']} | "
                             f"{len(rows)} overených riešení | {h['steps']} krokov, lr {h['lr']}, hodnosť {h['rank']}",
                    "predpoklad": {k: h[k] for k in ("slabina", "pricina", "zmena", "ocakava", "vyvrati")},
                    "spec": {k: h[k] for k in ("typy", "formy", "styl", "n")}})
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--hypotezy", action="store_true")
    ap.add_argument("--material", action="store_true")
    ap.add_argument("--limit-hod", type=float, default=6.0, help="časový rozpočet materiálu spolu (hodiny)")
    a = ap.parse_args(argv)
    BANKA.mkdir(parents=True, exist_ok=True)
    if a.diag:
        diag()
    if a.hypotezy:
        dg = json.loads((BANKA / "diag.json").read_text(encoding="utf-8"))
        vsetky = []
        for oblast, pocet in POCTY.items():
            hs = navrhni(oblast, pocet, dg)
            for i, h in enumerate(hs, 1):
                vsetky.append({**h, "oblast": oblast, "id": f"{PREFIX[oblast]}{i:02d}"})
        (BANKA / "navrhy.json").write_text(json.dumps(vsetky, ensure_ascii=False, indent=1), encoding="utf-8")
        log("hypotezy spolu", len(vsetky), {o: sum(1 for h in vsetky if h["oblast"] == o) for o in POCTY})
    if a.material:
        from evo.engine import noc as N
        from nova.tokenizer import NovaTokenizer
        from evo.engine import obnova as O
        tok = NovaTokenizer.load(O._tok())
        navrhy = json.loads((BANKA / "navrhy.json").read_text(encoding="utf-8"))
        avoid, seen = N.avoid_all(), N.seen_hashes() | H.seen_items()
        pool: dict = {}
        mats: dict = {}
        vz = vzory_logiky()
        rozpocet = a.limit_hod * 3600 / max(1, len(navrhy))
        t0 = time.time()
        for i, h in enumerate(navrhy):
            zvysok = a.limit_hod * 3600 - (time.time() - t0)
            mats[h["id"]] = material_hypotezy(h["oblast"], h, h["id"], pool, avoid, seen, dlzka_tok=lambda s: len(tok.encode(s)),
                                              vzory=vz, limit_s=max(300, min(2 * rozpocet, zvysok / max(1, len(navrhy) - i))))
        banka = zapis_banku(navrhy, mats)
        (BANKA / "hypotezy.json").write_text(json.dumps(banka, ensure_ascii=False, indent=1), encoding="utf-8")
        log("banka hotová", len(banka), "riešení spolu", sum(h["n_material"] for h in banka), "jedinečných", len(pool),
            "odtlačok", H.fp(banka))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
