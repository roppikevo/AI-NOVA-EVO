"""Patch 208 (the Creator 21.11): what the hypotheses of the teachers are worth.

    python -m evo.engine.hyp_report [evo/director/log.jsonl]

- the hypotheses whose kind of cause changed against the last one of their family, against those where only the
  settings changed: the average text gain and how often they passed (if both are about the same, the distinctness
  thresholds are stricter than they need be - a basis for the Creator's decision, never changed by itself);
- how many new hypotheses were well explained (quality >= 2) and how many vague (<= 1); above VAGUE_LIMIT the
  rule "the mechanism must change, not only the settings" is proposed;
- every teacher's conclusions (explanation refuted / training fell short / confirmed) - whose explanations hold.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

VAGUE_LIMIT = 0.5
# patch 209 (the Creator 21.11): until GROUP_UNTIL hypotheses are judged, the 9 kinds of causes are shown in 4 groups
# (too few per kind to read anything); after that the 9 kinds, and a kind never used is flagged (merging it is proposed,
# never done by itself)
GROUP_UNTIL = 20
GROUPS = {"materiál": ("shallow_material", "missing_step", "format_dependence"),
          "tréning": ("too_few_steps", "lr_too_high", "lr_too_low", "mix"),
          "zabúdanie a interferencia": ("forgetting", "interference")}


def group_of(kind: str | None) -> str:
    return next((g for g, ks in GROUPS.items() if kind in ks), "iné")


def kinds(outcomes: list[dict]) -> dict:
    """The kinds of causes of the judged hypotheses - in 4 groups until GROUP_UNTIL of them, then the 9 kinds."""
    from evo.learning.teacher_deepseek import CAUSE_KINDS

    used = Counter(e.get("cause_kind") for e in outcomes if e.get("cause_kind"))
    n = sum(used.values())
    if n < GROUP_UNTIL:
        g = Counter()
        for k, v in used.items():
            g[group_of(k)] += v
        return {"grouped": True, "why": f"{n} hypotéz s druhom príčiny (< {GROUP_UNTIL}): zlučujem do 4 skupín",
                "counts": dict(g)}
    return {"grouped": False, "why": f"{n} hypotéz s druhom príčiny (>= {GROUP_UNTIL}): 9 druhov",
            "counts": {k: used.get(k, 0) for k in CAUSE_KINDS},
            "unused": [k for k in CAUSE_KINDS if not used.get(k)]}


def events(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            if '"hyp_' not in line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def report(evs: list[dict]) -> dict:
    outcomes = [e for e in evs if e.get("event") == "hyp_outcome"]
    groups: dict[str, list[dict]] = defaultdict(list)
    for e in outcomes:
        ch = (e.get("mechanism") or {}).get("changed")
        groups["changed" if ch else "unchanged" if ch is False else "first"].append(e)
    gains = {k: {"n": len(v), "mean_gain": _mean([x["gain_percent"] for x in v if isinstance(x.get("gain_percent"), (int, float))]),
                 "accepted": sum(1 for x in v if x.get("accepted"))} for k, v in groups.items()}
    q = [e for e in evs if e.get("event") == "hyp_quality"]
    buffered = [e for e in evs if e.get("event") == "hyp_buffered"]
    new_good = sum(1 for e in buffered if (e.get("mechanism") or {}).get("changed") and (e.get("quality") or 0) >= 2)
    new_vague = sum(1 for e in buffered if (e.get("mechanism") or {}).get("changed") and (e.get("quality") or 0) <= 1)
    new_vague += sum(1 for e in q if e.get("refused") and (e.get("quality") or 0) <= 1)
    share = round(new_vague / (new_good + new_vague), 3) if new_good + new_vague else None
    teachers: dict[str, Counter] = defaultdict(Counter)
    for e in outcomes:
        teachers[str(e.get("author"))][e.get("zaver") or "?"] += 1
    return {"outcomes": len(outcomes), "by_mechanism": gains,
            "quality": dict(Counter(e.get("quality") for e in q)),
            "refused": sum(1 for e in q if e.get("refused")),
            "nove_a_kvalitne": new_good, "nove_a_vagne": new_vague, "vague_share": share,
            "propose_stricter_rule": share is not None and share > VAGUE_LIMIT,
            "teachers": {k: dict(v) for k, v in teachers.items()}, "kinds": kinds(outcomes)}


def text(r: dict) -> str:
    g = r["by_mechanism"]

    def line(k, label):
        x = g.get(k)
        return f"{label}: {x['n']} pokusov, priemerné zlepšenie textu {x['mean_gain']} %, prijaté {x['accepted']}" if x else f"{label}: žiadne"
    k = r.get("kinds") or {}
    out = [f"Druhy príčin: {k.get('why', '')}", f"Vyhodnotených hypotéz: {r['outcomes']}",
           line("changed", "so zmeneným mechanizmom"), line("unchanged", "bez zmeny mechanizmu"),
           line("first", "prvé vo svojej rodine"),
           f"kvalita vysvetlení (0-3): {r['quality']}, odmietnutých pri vstupe: {r['refused']}",
           f"nové a kvalitné: {r['nove_a_kvalitne']}, nové a vágne: {r['nove_a_vagne']}"
           + (f" (podiel vágnych {r['vague_share']})" if r["vague_share"] is not None else "")]
    if r["propose_stricter_rule"]:
        out.append(f"NÁVRH: vágnych je viac ako {VAGUE_LIMIT:.0%} - sprísniť pravidlo: musí sa zmeniť mechanizmus, nielen nastavenia")
    out.append(f"druhy príčin: {k.get('counts')}")
    if k.get("unused"):
        out.append(f"nepoužité druhy (navrhujem zlúčiť, nič sa nemení samo): {', '.join(k['unused'])}")
    for t, c in r["teachers"].items():
        out.append(f"učiteľ {t}: {c}")
    return "\n".join(out)


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evo/director/log.jsonl")
    print(text(report(events(p))))
