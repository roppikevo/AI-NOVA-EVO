"""Patch 218 (the Creator 23.11): a SHADOW of the slow-forgetting rule - it decides nothing.

The judge goes on with today's rule (abilities.drift: the challenger against the BEST champion board since DRIFT_SINCE).
Beside it, after the live attempt is judged, the shadow writes to evo/director/shadow_drift.jsonl, for every metric but
writing:
  max        today's rule: the best board (champion, accuracy), p, and whether the metric is in today's `worse`
  median     the median of the champion boards since DRIFT_SINCE, one board per version (its release board - the first
             one of that version holding the metric); an even count = the mean of the two middle accuracies, and the
             test is made against BOTH middle boards (the larger p, the direction against both: a mean has no items)
  p_median   McNemar against the median, its own Holm over the metrics where the challenger lost more items than it won
  flag       significant against the median AND below the current champion's accuracy
  replicate  only the flagged metrics, measured again on the replicate sample (the challenger and the median boards,
             not recorded in the board history), Holm over the flagged only; else `unreplicated`
  champion   the third column: significantly worse than the current champion itself (McNemar, Holm over the suite,
             lost more than won)
A failure of the shadow is logged and never stops the director.

    python -m evo.engine.shadow_drift history      # the select stage for the challengers already judged (no replicate)
    python -m evo.engine.shadow_drift report       # the funnel of the shadow file
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

SHADOW = Path("evo/director/shadow_drift.jsonl")
STORE = Path("evo/director/shadow_boards.json")       # the median boards on the replicate sample, measured once


def version_boards(rows: list[dict], metric: str, since: str) -> dict[str, dict]:
    """One board per champion version: the first board of that version (by date) since `since` holding the metric."""
    out: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: str(r.get("date", ""))):
        if r.get("role", "champion") != "champion" or str(r.get("date", "")) < since:
            continue
        b = (r.get("board") or {}).get(metric)
        if b and b.get("correct") and r["name"] not in out:
            out[r["name"]] = b
    return out


def median_of(boards: dict[str, dict]) -> tuple[list[str], float] | None:
    """The middle version(s) by accuracy and the median accuracy (an even count: the mean of the two middle ones)."""
    if not boards:
        return None
    order = sorted(boards, key=lambda n: (boards[n]["accuracy"], n))
    k = len(order)
    mids = [order[k // 2]] if k % 2 else [order[k // 2 - 1], order[k // 2]]
    return mids, round(sum(boards[m]["accuracy"] for m in mids) / len(mids), 4)


def _against(bases: list[str], after: str) -> dict | None:
    """McNemar of `after` against every base: the largest p, and lost > won against all of them."""
    from evo.learning.skills import mcnemar

    ts = [mcnemar(b, after) for b in bases if b and len(b) == len(after)]
    if not ts or len(ts) != len(bases):
        return None
    return {"p": max(t["p"] for t in ts), "lost_more": all(t["only_a"] > t["only_b"] for t in ts),
            "tests": [{"only_a": t["only_a"], "only_b": t["only_b"], "p": t["p"]} for t in ts]}


def select_stage(rows: list[dict], champion: str, champion_board: dict, after: dict, today_worse: list[str] | None,
                 since: str | None = None, alpha: float = 0.05) -> dict:
    """The shadow on the select sample, every metric but writing."""
    from evo.engine import abilities as A
    from evo.learning.skills import holm, mcnemar

    since = since or A.DRIFT_SINCE
    out: dict[str, dict] = {}
    for k, v in after.items():
        if k == A.WRITING or not v.get("correct"):
            continue
        boards = version_boards(rows, k, since)
        if not boards:
            continue
        best = max(boards, key=lambda n: boards[n]["accuracy"])
        tb = mcnemar(boards[best]["correct"], v["correct"]) if len(boards[best]["correct"]) == len(v["correct"]) else None
        med = median_of(boards)
        tm = _against([boards[m]["correct"] for m in med[0]], v["correct"]) if med else None
        cb = (champion_board or {}).get(k) or {}
        tc = mcnemar(cb["correct"], v["correct"]) if cb.get("correct") and len(cb["correct"]) == len(v["correct"]) else None
        out[k] = {"after": v["accuracy"], "champion": cb.get("accuracy"),
                  "max": {"board": best, "accuracy": boards[best]["accuracy"], "p": tb and tb["p"],
                          "in_worse": k in (today_worse or [])},
                  "median": {"boards": med[0], "accuracy": med[1], "versions": len(boards)} if med else None,
                  "_tm": tm, "_tc": tc}
    sig_m = holm({k: (r["_tm"]["p"] if r["_tm"] and r["_tm"]["lost_more"] else 1.0) for k, r in out.items()}, alpha)
    sig_c = holm({k: (r["_tc"]["p"] if r["_tc"] and r["_tc"]["only_a"] > r["_tc"]["only_b"] else 1.0)
                  for k, r in out.items()}, alpha)
    for k, r in out.items():
        tm, tc = r.pop("_tm"), r.pop("_tc")
        r["p_median"] = tm and tm["p"]
        r["significant_median"] = bool(sig_m.get(k)) and bool(tm and tm["lost_more"])
        r["flag"] = r["significant_median"] and r["champion"] is not None and r["after"] < r["champion"]
        r["worse_than_champion"] = bool(sig_c.get(k)) and bool(tc and tc["only_a"] > tc["only_b"])
        r["p_champion"] = tc and tc["p"]
    return out


def replicate_stage(stage: dict, rep_after: dict, rep_median: dict[str, dict], alpha: float = 0.05) -> dict:
    """The flagged metrics on the replicate sample: against the median board(s), Holm over the flagged only."""
    from evo.learning.skills import holm

    flagged = [k for k, r in stage.items() if r["flag"]]
    tests = {}
    for k in flagged:
        a = (rep_after.get(k) or {}).get("correct")
        bases = [((rep_median.get(m) or {}).get(k) or {}).get("correct") for m in stage[k]["median"]["boards"]]
        tests[k] = _against(bases, a) if a and all(bases) else None
    sig = holm({k: (t["p"] if t and t["lost_more"] else 1.0) for k, t in tests.items()}, alpha) if tests else {}
    return {"flagged": flagged, "replicated": [k for k in flagged if sig.get(k) and tests[k] and tests[k]["lost_more"]],
            "unreplicated": [k for k in flagged if not (sig.get(k) and tests[k] and tests[k]["lost_more"])],
            "tests": {k: t and {"p": t["p"], "lost_more": t["lost_more"]} for k, t in tests.items()}}


def funnel(stage: dict, rep: dict | None) -> dict:
    return {"max_worse": sorted(k for k, r in stage.items() if r["max"]["in_worse"]),
            "median_flag": sorted(k for k, r in stage.items() if r["flag"]),
            "replicated": sorted((rep or {}).get("replicated", [])),
            "worse_than_champion": sorted(k for k, r in stage.items() if r["worse_than_champion"])}


def store_load() -> dict:
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def run(state: dict, world, rec: dict, challenger: str, cmp: dict, champion: str) -> dict | None:
    """The shadow of one judged attempt (called by the director after the verdict, before the challenger is thrown
    away). `champion`: the champion the challenger was judged against (a released challenger is the champion by now)."""
    from evo.engine import abilities as A

    after = state.get("_last_board")
    rows = A.load()
    before = A.board_of(champion, rows)
    if not after or not before:
        return None
    worse = list((cmp or {}).get("worse") or [])
    stage = select_stage(rows, champion, before, after, worse)
    rep = None
    flagged = [k for k, r in stage.items() if r["flag"]]
    if flagged and hasattr(world, "shadow_measure"):
        rep_after = world.shadow_measure(challenger, flagged) or {}
        store = store_load()
        mids = sorted({m for k in flagged for m in stage[k]["median"]["boards"]})
        for m in mids:
            have = store.get(m, {})
            need = [k for k in flagged if m in stage[k]["median"]["boards"] and k not in have]
            ck = Path("evo/releases") / m / "nova_model_fp32.pt"
            if need and ck.exists():
                got = world.shadow_measure(str(ck), need) or {}
                store[m] = {**have, **got}
        STORE.parent.mkdir(parents=True, exist_ok=True)
        STORE.write_text(json.dumps(store), encoding="utf-8")
        rep = replicate_stage(stage, rep_after, store)
    out = {"time": time.time(), "date": time.strftime("%Y-%m-%d %H:%M"), "attempt": state.get("attempts"),
           "recipe": rec.get("recipe"), "champion": champion, "accepted": bool(rec.get("released")),
           "funnel": funnel(stage, rep), "replicate": rep, "metrics": stage}
    SHADOW.parent.mkdir(parents=True, exist_ok=True)
    with SHADOW.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    return out


def history(since_date: str = "2026-11-20 13:40", champion: str = "NOVA8-88M-v3-v61") -> dict:
    """The select stage for the challengers already judged against one champion (their boards are kept; their
    checkpoints are not, so no replicate stage). Today's `worse` is recomputed by today's drift rule."""
    from evo.engine import abilities as A

    rows = A.load()
    cb = A.board_of(champion, rows)
    n = {"challengers": 0, "max_worse": 0, "median_flag": 0, "worse_than_champion": 0, "flag_and_champion": 0}
    per_metric: dict[str, list[int]] = {}
    for r in rows:
        if r.get("role") != "challenger" or str(r.get("date", "")) < since_date:
            continue
        today = [d["metric"] for d in A.drift(rows, cb, r["board"])]
        st = select_stage(rows, champion, cb, r["board"], today)
        n["challengers"] += 1
        f = funnel(st, None)
        n["max_worse"] += bool(f["max_worse"])
        n["median_flag"] += bool(f["median_flag"])
        n["worse_than_champion"] += bool(f["worse_than_champion"])
        n["flag_and_champion"] += bool(set(f["median_flag"]) & set(f["worse_than_champion"]))
        for k in set(f["max_worse"]) | set(f["median_flag"]) | set(f["worse_than_champion"]):
            c = per_metric.setdefault(k, [0, 0, 0])
            c[0] += k in f["max_worse"]
            c[1] += k in f["median_flag"]
            c[2] += k in f["worse_than_champion"]
    return {"since": since_date, "champion": champion, **n, "per_metric": per_metric}


def report(path: Path = SHADOW) -> dict:
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []
    tot = {"attempts": len(recs)}
    for key in ("max_worse", "median_flag", "replicated", "worse_than_champion"):
        tot[key] = sum(1 for r in recs if r["funnel"][key])
    tot["replicated_and_champion"] = sum(1 for r in recs if set(r["funnel"]["replicated"]) & set(r["funnel"]["worse_than_champion"]))
    return tot


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    print(json.dumps(history() if cmd == "history" else report(), ensure_ascii=False, indent=1))
