"""Časť 5 balíka - Zdravie (patch 258). Stav beží / čaká / stojí a dôvod. ALARM len pri tichu: karta stojí dlhšie ako
30 min a nikde nie je zapísaný dôvod. „Čaká na hypotézu“ je zapísaný dôvod, ALARM nevyvolá. Nič nespúšťa ani neprerušuje.

    python -m evo.engine.zdravie        (cron každých 5 min)
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from evo.engine import historia as H

ZDRAVIE = "zdravie.jsonl"
STAV = "zdravie-stav.json"
TICHO_MIN = 30
BEZI_UTIL = 20


def posud(util: int, stoji_min: float, dovod: str | None) -> dict:
    if util >= BEZI_UTIL:
        return {"stav": "beží", "dovod": dovod or "karta pracuje", "alarm": False}
    if dovod:
        return {"stav": "čaká", "dovod": dovod, "alarm": False}
    if stoji_min > TICHO_MIN:
        return {"stav": "stojí", "dovod": None, "alarm": True,
                "alarm_text": f"ALARM: karta stojí {int(stoji_min)} min bez zapísaného dôvodu"}
    return {"stav": "stojí", "dovod": None, "alarm": False}


def _util() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return int(out[0]) if out else 0
    except Exception:
        return 0


def _dovod(now: float) -> str | None:
    """Zapísaný dôvod z posledných 30 min: riaditeľ (waiting_for_hypothesis...), rotácia, alebo stav STOP."""
    for f in (Path("evo/director/director.log"),):
        try:
            last = f.read_text(encoding="utf-8").splitlines()[-1]
            if now - f.stat().st_mtime < TICHO_MIN * 60 and "waiting" in last:
                return "riaditeľ: " + last.split(" ", 2)[-1]
        except (OSError, IndexError):
            pass
    try:
        rot = Path("evo/director/rotacia/zaznamy.jsonl")
        r = json.loads(rot.read_text(encoding="utf-8").splitlines()[-1])
        if now - rot.stat().st_mtime < TICHO_MIN * 60 and r.get("dovod"):
            return "rotácia: " + str(r["dovod"])[:120]
    except (OSError, IndexError, ValueError):
        pass
    if Path("evo/director/STOP_TESTY").exists():
        return "STOP_TESTY (Tvorca)"
    return None


def run() -> dict:
    now = time.time()
    util = _util()
    f = H.DIR / STAV
    st = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if util >= BEZI_UTIL:
        st["stoji_od"] = None
    elif not st.get("stoji_od"):
        st["stoji_od"] = now
    stoji_min = (now - st["stoji_od"]) / 60 if st.get("stoji_od") else 0.0
    rec = {**posud(util, stoji_min, _dovod(now)), "util": util, "stoji_min": round(stoji_min, 1), "kedy": H._now()}
    H.DIR.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(st), encoding="utf-8")
    H._append(ZDRAVIE, rec)
    if rec["alarm"]:
        print(rec["alarm_text"], flush=True)
    return rec


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
