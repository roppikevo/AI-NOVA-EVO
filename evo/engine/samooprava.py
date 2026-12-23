"""Slučka samoopravy (Tvorca 6.12 20:20): hľadanie začiatku. NIE JE TO TRÉNING.

- kmeň je zmrazený 170M (evo/director/kept/NOVA8-170M-koniec-1415000.pt), blok 240 sa nenačíta, nič sa neučí;
- najprv ide pôvodné myslenie jadra; ak ho overovač prijme, hľadanie sa nespustí;
- inak sa skúšajú začiatky v poradí zadania (každé pozorovanie v tvare jadra `(k) lamp X is on/off;`), berie sa prvý,
  ktorého reťaz overovač prijme; riešiteľ číslo nepovie;
- do pamäte sa zapíše, či myslenie prijal overovač hneď, či začiatok opravil overovač, alebo či nesedel žiadny;
- úlohy, kde nesedel žiadny začiatok, sa len spočítajú (aj koľko z nich sa točí) - trieda sa neotvára, blok sa nestavia;
- známku píše overovač mimo jadra (pravidlá zo zadania, predpoklad = aktuálny fakt, záver = doslovné pozorovanie s
  opačným stavom, „contradict“). Skóre je skóre jadra s overovačom, nie jadra; šampión sa tým nemení.

    python -m evo.engine.samooprava <súbor so sadou (json: {"items": [...]} alebo {"sets": {...}})> [kľúč sady]
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

TRUNK = "evo/director/kept/NOVA8-170M-koniec-1415000.pt"
PAMAT = Path("evo/director/samooprava/pamat.jsonl")
CAP = 80
OBS = re.compile(r"\((\d)\)\s*lamp\s+([A-Z])\s+is\s+(on|off)", re.I)
RULE = re.compile(r"if\s+lamp\s+([A-Z])\s+is\s+(on|off),?\s+(?:then\s+)?lamp\s+([A-Z])\s+is\s+(on|off)", re.I)


def fits(it: dict, th: str) -> bool:
    """The overseer outside the core: does the chain fit the task?"""
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    rules = {((a[0], bool(a[1])), (b[0], bool(b[1]))) for a, b in it["struct"]["rules"]}
    obs = list(OBS.finditer(th or ""))
    if len(obs) < 2 or not re.search(r"contradict", th, re.I):
        return False
    k, L, s = int(obs[0].group(1)), obs[0].group(2).upper(), obs[0].group(3).lower() == "on"
    if not (1 <= k <= len(facts) and facts[k - 1] == (L, s)):
        return False
    cur = (L, s)
    for a, b, c, d in RULE.findall(th[obs[0].end():obs[-1].start()]):
        r = ((a.upper(), b.lower() == "on"), (c.upper(), d.lower() == "on"))
        if r not in rules or r[0] != cur:
            return False
        cur = r[1]
    j, L2, s2 = int(obs[-1].group(1)), obs[-1].group(2).upper(), obs[-1].group(3).lower() == "on"
    return 1 <= j <= len(facts) and facts[j - 1] == (L2, s2) and L2 == cur[0] and s2 != cur[1] and j != k


def toci_sa(th: str) -> bool:
    r = [(a.upper(), b.lower(), c.upper(), d.lower()) for a, b, c, d in RULE.findall(th or "")]
    return len(r) != len(set(r)) or any(a == c for a, _, c, _ in r) or (len(r) >= 3 and not re.search(r"contradict", th or "", re.I))


def starts(it: dict) -> list[str]:
    return [f"({n + 1}) lamp {f[0]} is {'on' if f[1] else 'off'};" for n, f in enumerate(it["struct"]["facts"])]


def second_pass(it: dict, second) -> dict | None:
    """Patch 247 (the Creator 8.12): only where the overseer accepted nothing - every attempt again in the same order
    (own thinking, then the starts in task order) with one change: at the digit of the closing observation the core
    writes its own SECOND choice and finishes greedily. The overseer only checks; the first fitting is kept."""
    for n, pre in enumerate([""] + starts(it)):
        th = second(it, pre)
        if th and fits(it, th):
            return {"stav": "druhá voľba čísla záveru", "myslenie": th, "zaciatok": n or None}
    return None


def solve(it: dict, think, second=None) -> dict:
    """think(it, prefix) -> the core's thinking (greedy). Returns the thinking kept and what happened. `second`
    (patch 247, off by default) is tried only when nothing else fits."""
    own = think(it, "")
    if fits(it, own):
        return {"stav": "overovač prijal myslenie jadra", "myslenie": own, "zaciatok": None}
    for n, pre in enumerate(starts(it)):
        th = think(it, pre)
        if fits(it, th):
            return {"stav": "začiatok opravil overovač", "myslenie": th, "zaciatok": n + 1}
    if second is not None:
        r2 = second_pass(it, second)
        if r2 is not None:
            return r2
    return {"stav": "nesedel žiadny začiatok", "myslenie": own, "zaciatok": None, "toci_sa": toci_sa(own)}


def remember(it: dict, r: dict, path: Path = PAMAT, run: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"date": time.strftime("%Y-%m-%d %H:%M"), "run": run,
           "uloha": hashlib.sha256(it["prompt"].encode()).hexdigest()[:12], "stav": r["stav"], "zaciatok": r["zaciatok"]}
    if "toci_sa" in r:
        rec["toci_sa"] = r["toci_sa"]
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summary(results: list[dict]) -> dict:
    c = Counter(r["stav"] for r in results)
    none = [r for r in results if r["stav"] == "nesedel žiadny začiatok"]
    return {**dict(c), "nesedel žiadny - z toho sa točí": sum(1 for r in none if r.get("toci_sa"))}


def _core_think(device: str = "cpu"):
    import torch

    from nova.generate import load_checkpoint_model
    from nova.stepper import Writer
    from nova.tokenizer import END_THINK_ID, EOS_ID, THINK_ID, NovaTokenizer
    ds = json.load(open("evo/engine/evo_state.json"))["best_known"]["dataset"]
    tok = NovaTokenizer.load(f"{ds}/tokenizer.json")
    model, _ = load_checkpoint_model(TRUNK)
    model = model.float().to(device).eval()

    def think(it, prefix=""):
        ids = [tok.lang_id(it["lang"])] + tok.encode(it["prompt"] + "\n") + [THINK_ID]
        pre = tok.encode(prefix) if prefix else []
        with torch.no_grad():
            w, out = Writer(model, ids, device), list(pre)
            for t in pre:
                w.push(t)
            for _ in range(CAP - len(pre)):
                nxt = int(w.logits.argmax())
                if nxt in (END_THINK_ID, EOS_ID):
                    break
                out.append(nxt)
                w.push(nxt)
        return tok.decode(out, skip_special=True)

    def second(it, prefix=""):
        """Patch 247: greedy thinking, then the closing observation's digit replaced by the core's own second choice
        (logits of the tokens that differ only in that digit) and the rest written greedily; None if no closing digit."""
        ids = [tok.lang_id(it["lang"])] + tok.encode(it["prompt"] + "\n") + [THINK_ID]
        pre = tok.encode(prefix) if prefix else []
        with torch.no_grad():
            w, out, logs = Writer(model, ids, device), list(pre), {}
            for t in pre:
                w.push(t)
            for _ in range(CAP - len(pre)):
                lg = w.logits
                nxt = int(lg.argmax())
                if nxt in (END_THINK_ID, EOS_ID):
                    break
                logs[len(out)] = lg.float().clone()
                out.append(nxt)
                w.push(nxt)
            text = tok.decode(out, skip_special=True)
            obs = list(OBS.finditer(text))
            if len(obs) < 2:
                return None
            pos = obs[-1].start(1)
            lens = [len(tok.decode(out[:m], skip_special=True)) for m in range(len(out) + 1)]
            i = next((m for m in range(len(out)) if lens[m] <= pos < lens[m + 1]), None)
            if i is None or i not in logs:
                return None
            piece, off = tok.decode([out[i]], skip_special=True), pos - lens[i]
            if not (0 <= off < len(piece) and piece[off].isdigit()):
                return None
            cand = {}
            for k in range(1, 10):
                e = tok.encode(piece[:off] + str(k) + piece[off + 1:])
                if len(e) == 1:
                    cand[e[0]] = float(logs[i][e[0]])
            others = [t for t in cand if t != out[i]]
            if out[i] not in cand or not others:
                return None
            alt = max(others, key=lambda t: cand[t])
            w, out2 = Writer(model, ids, device), out[:i] + [alt]
            for t in out2:
                w.push(t)
            for _ in range(CAP - len(out2)):
                nxt = int(w.logits.argmax())
                if nxt in (END_THINK_ID, EOS_ID):
                    break
                out2.append(nxt)
                w.push(nxt)
        return tok.decode(out2, skip_special=True)

    think.second = second
    return think, model, tok


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    d = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    items = d["items"] if "items" in d else d["sets"][argv[1]]
    think, model, tok = _core_think()
    run = f"{Path(argv[0]).name}:{argv[1] if len(argv) > 1 else 'items'}"
    results = []
    for it in items:
        r = solve(it, think)
        remember(it, r, run=run)
        results.append(r)
    from evo.engine import classes as K
    from evo.learning import skills
    ctx = [{**it, "prompt": it["prompt"] + "\n<think>" + r["myslenie"] + "</think>", "sep": ""} for it, r in zip(items, results)]
    picks = skills.score_options(model, tok, ctx, "cpu", batch=8)
    corr = "".join(str(int(p == it["answer"])) for p, it in zip(picks, items))
    lamps = K.lamp_columns(items, [r["myslenie"] for r in results], corr)["correct_hybrid"]
    s = summary(results)
    print(json.dumps({"run": run, "n": len(items), "lampy_jadro_s_overovacom": lamps.count("1"), **s}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
