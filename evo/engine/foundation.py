"""Patch 219 (the Creator 23.11, "ok sprav"): the foundation of the core, REPORTED beside every judged attempt - the
judge never reads it. Three questions a better number does not answer:

  binding     does a fact survive a form of the question never trained? (skills/recall new vs form; form/new per kind)
  negation    does "not" survive a chain? (conflict after thinking by state changes along the chain, and from an
              "off" start - board-only, no new inference)
  transfer    does thinking help a kind it was never practised on? (logic-if, ordering: the same items at once and after
              the core's own thinking - measured on the challenger after the verdict and once per champion)

Written to evo/director/foundation.jsonl: the challenger beside the champion. A failure never stops the director.

    python -m evo.engine.foundation report      # the last attempts, the challenger minus the champion
"""
from __future__ import annotations

import json
import time
from pathlib import Path

LOG = Path("evo/director/foundation.jsonl")
CHAMPS = Path("evo/director/foundation_champions.json")


def _champions() -> dict:
    try:
        return json.loads(CHAMPS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def champion_transfer(world, name: str, checkpoint: str) -> dict:
    store = _champions()
    if name not in store and hasattr(world, "transfer"):
        got = world.transfer(checkpoint)
        if got:
            store[name] = got
            CHAMPS.parent.mkdir(parents=True, exist_ok=True)
            CHAMPS.write_text(json.dumps(store), encoding="utf-8")
    return store.get(name, {})


def _short(tr: dict) -> dict:
    return {k: {x: v[x] for x in ("direct", "think", "gain", "p")} for k, v in (tr or {}).items()}


def deltas(champ: dict, chall: dict) -> dict:
    """The challenger minus the champion on the headline numbers."""
    out = {}
    b0, b1 = champ.get("binding") or {}, chall.get("binding") or {}
    if b0 and b1:
        out["recall_form"] = round(b1["recall_form"] - b0["recall_form"], 4)
        out["binding_gap"] = round(b1["gap"] - b0["gap"], 4)
    n0, n1 = (champ.get("negation") or {}).get("by_changes", {}), (chall.get("negation") or {}).get("by_changes", {})
    for k in n0:
        if k in n1:
            out[f"negation_changes_{k}"] = round(n1[k]["accuracy"] - n0[k]["accuracy"], 4)
    s0, s1 = (champ.get("negation") or {}).get("chain_start", {}), (chall.get("negation") or {}).get("chain_start", {})
    if "off" in s0 and "off" in s1:
        out["negation_off_start"] = round(s1["off"]["accuracy"] - s0["off"]["accuracy"], 4)
    t0, t1 = champ.get("transfer") or {}, chall.get("transfer") or {}
    for k in t0:
        if k in t1:
            out[f"{k}_gain"] = round(t1[k]["gain"] - t0[k]["gain"], 4)
    return out


def run(state: dict, world, rec: dict, challenger: str, champion: dict) -> dict | None:
    """After the verdict, before the challenger is thrown away. `champion` = the dict of the core it was judged against."""
    from evo.engine import abilities as A

    after = state.get("_last_board")
    before = A.board_of(champion["name"])
    if not after or not before:
        return None
    ch = A.foundation(before)
    cl = A.foundation(after)
    ch["transfer"] = _short(champion_transfer(world, champion["name"], champion.get("checkpoint", "")))
    cl["transfer"] = _short(world.transfer(challenger) if hasattr(world, "transfer") else {})
    out = {"time": time.time(), "date": time.strftime("%Y-%m-%d %H:%M"), "attempt": state.get("attempts"),
           "recipe": rec.get("recipe"), "champion": champion["name"], "accepted": bool(rec.get("released")),
           "champion_side": ch, "challenger_side": cl, "delta": deltas(ch, cl)}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    return out


def report(path: Path = LOG, last: int = 20) -> list[dict]:
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []
    return [{"date": r["date"], "recipe": r["recipe"], "accepted": r["accepted"], **r["delta"]} for r in recs[-last:]]


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=1))
