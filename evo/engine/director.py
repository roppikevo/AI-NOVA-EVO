"""
The director: NOVA runs its own improvement loop, day after day, without anybody queueing jobs.

    python -m evo.engine.director                 # runs until evo/director/STOP exists
    python -m evo.engine.director --smoke         # one tiny attempt end to end (nothing is released)

One cycle:
    1. pick a recipe - a way to learn, or a change of its own structure (one more layer, a wider or narrower
       local view: nova/surgery.py); the ones that produced accepted champions are tried more often, and a
       winner gets variations of itself (other learning rate, data mix, length)
    2. train a challenger from the current champion (the champion itself is never modified)
    3. the judge compares challenger and champion on text nobody trained on (evo.engine.judge)
    4. accepted -> frozen as the next release (backup, git tag), it becomes the champion
       rejected -> thrown away
    5. a released champion is on probation: checked once more against its predecessor on fresh text; if it is
       significantly worse, the director steps back to the predecessor
    6. report for the Creator (Slovak) in evo/director/report.txt and in the agent outbox
While the GPU trains, the CPU works on the side: a teacher writes texts for the weakest language, or the
next part of clean web text is fetched.

When PLATEAU attempts in a row are rejected, the champion has taken what this size and data can give:
the director starts the next generation - a bigger model trained from scratch (in resumable segments) -
and makes it the champion if the judge says it is better.

Robust by construction:
  * the whole state is in evo/director/state.json and is written after every step; after a restart of the
    server the loop simply continues (an attempt that was cut off counts as failed)
  * a recipe that fails twice in a row rests for a day
  * the GPU is never taken from somebody else: if another job holds it, the director waits
  * evo/director/STOP ends the loop after the running step; the Creator's word stands above it
  * the director chooses the strategy, never the rules: what "better" means is the sealed constitution
    (evo.engine.constitution); if the rules or the held-out texts change, it halts and releases nothing
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

DIR = Path("evo/director")
STATE, LOG, STOP, REPORT = DIR / "state.json", DIR / "log.jsonl", DIR / "STOP", DIR / "report.txt"
OUTBOX = Path.home() / "nova-agent" / "outbox"
PY = sys.executable

TOPIC_STEPS = 4000      # training on a topic's material (see evo.learning.topics)
TOPIC_GAP_H = 24        # at most one topic of its own (from its weak spots) per this many hours
PLATEAU = 16           # rejected attempts in a row before a new generation is trained from scratch (the slow way)
EXPLORE_AFTER = 6      # rejected attempts in a row before the director measures an architecture candidate by itself
EXPLORE_STEPS = 18000  # length of such a short run (the same as in every tournament so far)
WAIT_RETRY_H = 0.1667    # waiting for a new hypothesis: one learning attempt per this many hours (new texts keep coming)
FRESH_RETRY_H = 72.0   # a rejected recipe that depends on new texts may be tried again on the same champion after this long
COOLDOWN_H = 24.0      # a recipe that failed twice in a row rests this long
DISCOUNT = 0.93
GPU_BUSY_MB = 1500     # more than this in use by somebody else -> wait
GPU_RESERVED = DIR / "GPU_RESERVED"   # "<pid> <why>": a long run of the Creator's holds the card while that process lives
SIDE_RAM_GB = 24       # free RAM a teacher on the CPU needs next to a training run
TEACHER = "Qwen3.6-35B-A3B"
MAX_OWN_RECIPES = 8    # recipes the director derived itself (variations of what worked)
LESSON_TESTS = 4       # controlled tests of its own lessons per champion (one setting of a known recipe moved)
EXPERIENCE_TESTS = 3   # attempts per champion proposed by its model of its own experience (evo.engine.experience)

# Memory anchor (the Creator 22.10: "nastav ochranu zabúdania"): an attempt learns with the champion it starts from as
# a teacher at a constant weight, so what the champion can do is not trained away (22.10: v4's logic-if/form, 0.645 and
# 0.58 on two independent samples, fell to ~0.38 after almost every later attempt, p=0.0001 on the replicate items).
# Every MEMORY_CONTROL_EVERY-th attempt trains without it - the controlled comparison that shows whether it helps.
MEMORY_WEIGHT = 0.4
MEMORY_CONTROL_EVERY = 4


def memory_flags(champion_checkpoint: str, attempt_no: int, steps: int, recipe: dict | None = None) -> list[str]:
    """The flags of the memory anchor for attempt `attempt_no` ([] for a control attempt or a recipe with its own teacher)."""
    if MEMORY_WEIGHT <= 0 or attempt_no % MEMORY_CONTROL_EVERY == 0:
        return []
    if recipe and "--teacher" in (recipe.get("flags") or {}):
        return []
    return ["--teacher", str(champion_checkpoint), "--teacher-weight", str(MEMORY_WEIGHT), "--teacher-until", str(int(steps)),
            "--teacher-keep"]


TRAIN_COMMON = ["--no-activate", "--batch-size", "64", "--warmup", "100", "--eval-every", "2000", "--patience", "99",
                "--extra-dirs", "data/teacher_v1,data/web_v1,data/self_v2,data/think_replay_v1", "--bulk-dir", "data/bulk_v1"]

# Trial and error, fast: every attempt is 15-30 minutes. WEAK is replaced by the champion's weakest language.
RECIPES: dict[str, dict[str, Any]] = {
    # --- ways to learn
    "gentle": {"steps": 4000, "flags": {"--lr": "2e-5", "--bulk-frac": "0.95", "--code-frac": "0.03"}},
    # the generation's own training, continued: the loss was still falling when its 300 000 steps ran out
    "continue": {"steps": 40000, "flags": {"--lr": "1e-4", "--bulk-frac": "0.8", "--code-frac": "0.05"}},
    "fresh-web": {"steps": 5000, "fresh": True, "flags": {"--lr": "5e-5", "--bulk-frac": "0.97", "--code-frac": "0.02"}},
    "weak-language": {"fresh": True, "steps": 4000, "flags": {"--lr": "3e-5", "--bulk-frac": "0.9", "--code-frac": "0.03",
                                               "--boost-lang": "WEAK", "--boost-frac": "0.5"}},
    "teachers": {"fresh": True, "steps": 3000, "flags": {"--lr": "3e-5", "--bulk-frac": "0.6", "--code-frac": "0.03",
                                          "--focus": "teacher", "--focus-frac": "0.5"}},
    "code": {"steps": 4000, "flags": {"--lr": "3e-5", "--bulk-frac": "0.8", "--code-frac": "0.25"}},
    # --- changes of its own structure, in place (nova/surgery.py): the edited model starts as an exact copy
    "one-more-layer": {"surgery": {"op": "add_layer"}, "steps": 6000,
                       "flags": {"--lr": "5e-5", "--warmup": "300", "--bulk-frac": "0.95", "--code-frac": "0.03"}},
    "wider-view": {"surgery": {"op": "kernel", "delta": 2}, "steps": 4000,
                   "flags": {"--lr": "4e-5", "--warmup": "300", "--bulk-frac": "0.95", "--code-frac": "0.03"}},
    "narrower-view": {"surgery": {"op": "kernel", "delta": -2}, "steps": 5000,
                      "flags": {"--lr": "4e-5", "--warmup": "300", "--bulk-frac": "0.95", "--code-frac": "0.03"}},
    # 4.11 (the Creator agreed): the optional lookup block of the core (nova/core8.py Retrieval) after block 2, only
    # the block trained (evo/learning/retrieval_train.py; its guided attention is help, logged separately)
    "memory-lookup": {"surgery": {"op": "add_retrieval", "layer": 2, "dim": 256, "wv": 4}, "steps": 4000,
                      "trainer": "retrieval", "flags": {"--lr": "1e-3"}},
    # 4.11 evening: the champion's own lookup block trained further, gently, on the other ways of asking too
    # 4.11 night: probes - in an unknown way of asking the block looks at the right fact 3.5 % of the time (form 0:
    # 96.5 %), though the asked number is there (probe 0.98, but read another way); from the question mark, the same
    # in every way, it finds it in 56-57 % of both. So the query is read at the last 6 positions, the block trained
    # (patch 163: refused - qbias at -30 never learned, the window stayed shut; training the block alone hurt
    # chain/arith/sequence. Patch 164: window starts at -6 with its own rate, the block keeps its output where
    # nothing is asked, lr 1e-4)
    "memory-lookup-window-keep": {"surgery": {"op": "widen_query", "qwin": 6, "start": -6.0}, "steps": 3000,
                             "trainer": "retrieval", "forms": "wide", "needs_lookup": True, "keep": 1.0,
                             "qbias_lr": 0.01, "flags": {"--lr": "1e-4"}},
    # 5.11 evening (the Creator: "máš povolenie konať podľa výsledku"): the copy head on the final state, learned
    # alone on text without being told where to look (experiment on v52: text -1.7 % dataset, no ability changed)
    "copy-head": {"surgery": {"op": "add_copy", "dim": 128, "start": -6.0}, "steps": 3000, "trainer": "copy",
                  "flags": {"--lr": "1e-3"}},
    # 8.11 (H-W4, the Creator: "začni"): packages on the whole replay + 3000 prepared backward (modus tollens) chain
    # tasks - outside the judge on v54: chain/new "no" 50 -> 65 of 77 (replicate 41 -> 60 of 69), nothing worse
    "modus-tollens": {"steps": 3000, "trainer": "package", "package": 16, "material": "data/recipes/modus_tollens",
                      "needs_material": True, "flags": {"--lr": "1e-4"}},
    # 11.11 (H-B2, the Creator: "dvojku"): packages on the whole replay + 12 000 conflict tasks (answer only), 12 000
    # steps - outside the judge on v54: conflict/new 0.49 -> 0.61 (better, replicate 0.55 -> 0.595), conflict/form
    # 0.51 -> 0.58 (0.54 -> 0.60), nothing worse on either sample; worked solutions (P) added nothing and hurt rulelab
    "conflict-many": {"steps": 12000, "trainer": "package", "package": 16, "material": "data/recipes/conflict_many",
                      "needs_material": True, "flags": {"--lr": "1e-4"}},
    # 12.11 (H-T1, the Creator: "povoľujem zmenu sudcu"): the same, the conflict tasks written as question <think> the
    # solver's way </think> answer - outside the judge on v55: conflict after thinking (sentences) 0.26 -> 0.545
    # (confirmation 0.26 -> 0.44); the direct answer 0.585 -> 0.505 (not significant), nothing significantly worse
    "conflict-think": {"steps": 12000, "trainer": "package", "package": 16, "material": "data/recipes/conflict_think",
                       "needs_material": True, "flags": {"--lr": "1e-4"}},
    # 13.11 (H-T2/H-T3/H-T4, the Creator 12.11 "súhlasím so zmenou sudcu"): thinking for deduction and conflict in one
    # material (without the orders, which thinking made worse) - outside the judge on v56: deduction after thinking
    # 0.65 -> 1.00 (both samples; unseen question form 0.59 -> 0.905), conflict after thinking kept 0.44 -> 0.49
    "think-logic": {"steps": 12000, "trainer": "package", "package": 16, "material": "data/recipes/think_logic",
                    "needs_material": True, "flags": {"--lr": "1e-4"}},
    # 14.11 (H-T8, the Creator 14.11 19:13 "(a) – áno"): the think-logic material and chains of 2, 3 and 4 syllogisms
    # (2000 each) written SHORT - only what follows at each step; outside the judge on v57 (4000 steps): a chain of 5,
    # never practised, after thinking 0.64 -> 0.987, chains of 2/3 1.00/0.997, nothing significant on the judge's board
    "think-chain": {"steps": 4000, "trainer": "package", "package": 16, "material": "data/recipes/think_chain",
                    "needs_material": True, "flags": {"--lr": "1e-4"}},
    # 18.11 (H-T11, the Creator "áno spusti"): think-chain with twice the traps (evo.learning.thinking.TRAP_MIX) -
    # outside the judge on v58: chains after thinking 0.69 -> 0.978 / 0.658 -> 0.97 (select / replicate), the traps
    # kept on both, nothing worse; its own material, so its own family (think-chain's variants lost traps)
    "think-chain-traps": {"steps": 4000, "trainer": "package", "package": 16, "material": "data/recipes/think_chain_traps",
                          "needs_material": True, "flags": {"--lr": "1e-4"}},
    "memory-lookup-forms": {"steps": 2000, "trainer": "retrieval", "forms": "wide", "needs_lookup": True,
                            "flags": {"--lr": "2e-4"}},
    # --- several models
    "collective": {"collective": True, "rounds": 2, "steps": 3000},
    # control for the collective: five clones with the SAME training (the collective's own settings, other seeds),
    # simply averaged - no specialities, no votes. Tells whether the organisation adds anything to plain averaging.
    "average-of-5": {"soup": 5, "steps": 3000, "flags": {"--lr": "1e-4", "--bulk-frac": "0.7", "--code-frac": "0.05"}},
}

# Next generations (bigger or newer cores), tried in this order when the champion stops improving.
# evo/director/ladder.json replaces this list: that is how a core that won a tournament is handed to the director
# (strategy, not constitution - the judge still decides whether the new generation takes the title).
LADDER = [{"line": "NOVA-53M", "override": {"d_model": 896, "d_state": 896, "num_layers": 12}, "steps": 300000}]


def load_ladder() -> list[dict]:
    f = DIR / "ladder.json"
    try:
        rows = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except (OSError, ValueError):
        rows = None
    if isinstance(rows, list) and all(isinstance(r, dict) and r.get("line") and isinstance(r.get("override"), dict) and r.get("steps")
                                      for r in rows):
        return rows
    return LADDER


# ------------------------------------------------------------------ state

def new_state(champion: str, name: str) -> dict:
    return {"champion": {"name": name, "checkpoint": champion}, "started": time.time(), "attempts": 0, "accepted": 0,
            "rejected_in_a_row": 0, "recipes": {}, "history": [], "releases": [name], "grow": None, "grown": [],
            "current": None, "seed": 7000, "interventions": []}


def load_state(path: Path | None = None) -> dict | None:
    path = path or STATE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_state(state: dict, path: Path | None = None) -> None:
    path = path or STATE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def log_event(rec: dict, path: Path | None = None) -> None:
    path = path or LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    full = {"time": time.time(), "date": time.strftime("%Y-%m-%d %H:%M"), **rec}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(full, ensure_ascii=False) + "\n")
    if path == LOG:
        try:                                    # everything that was judged goes into the experiment ledger
            from evo.engine import ledger

            ledger.record(ledger.from_director_event(full))
        except Exception:
            pass


def next_release_name(name: str) -> str:
    m = re.match(r"^(.*)-v(\d+)$", name)
    return f"{m.group(1)}-v{int(m.group(2)) + 1}" if m else f"{name}-v2"


def free_release_name(name: str, exists: Callable[[str], bool] | None = None, params: int | None = None) -> str:
    """Next version of `name` that has no release folder yet (a release is never overwritten).

    A champion that changed its size starts a new line: NOVA-24M-v3 with 25.3 M parameters -> NOVA-25M-v1."""
    exists = exists or (lambda n: (Path("evo/releases") / n).exists())
    m = re.match(r"^(.*?)-(\d+)M-v\d+$", name)
    if params and m and int(round(params / 1e6)) != int(m.group(2)):
        name = f"{m.group(1)}-{int(round(params / 1e6))}M-v0"
    new = next_release_name(name)
    while exists(new):
        new = next_release_name(new)
    return new


# ------------------------------------------------------------------ choosing

def recipe_stats(state: dict, name: str) -> dict:
    return state["recipes"].setdefault(name, {"runs": 0.0, "gain": 0.0, "fails": 0, "rest_until": 0.0})


BLEND_OLDS = 6          # older champions of the line the champion is blended with (patch 158)
BLEND_SHARE = 0.3       # their share: 3.11 0.3*v31 + 0.7*v39 passed every rule of the judge (text -0.59 %, vault -0.51 %)
BLEND_DEEP = 16         # 4.11: when nothing else is left, blends reach this many older champions back (patch 159)
BLEND_SHARES_MORE = (0.15, 0.5)   # ... and try other shares than BLEND_SHARE


def can_think(name: str) -> bool:
    """13.11: an older champion measured on every ability after thinking (THINK_METRICS). Blended in, one that never
    learned to think only pulls the thinking down (12.11-13.11: every blend refused, most for conflict/deduction after
    thinking significantly worse)."""
    from evo.engine import abilities

    board = abilities.board_of(name)
    return board is None or all(m in board for m in abilities.THINK_METRICS)     # never measured: the judge decides


def blend_recipes(state: dict) -> dict[str, dict]:
    """3.11 (the Creator: "nech riaditeľ dokáže cielene skúšať kombinovanie rôznych silných stránok predchádzajúcich
    generácií"): w = a * older champion + (1 - a) * champion, no training at all (~2 min of the card to judge)."""
    champ = (state.get("champion") or {}).get("name", "")
    line = re.sub(r"-v\d+$", "", champ)
    olds = [r for r in reversed(state.get("releases", [])) if r != champ and re.sub(r"-v\d+$", "", r) == line
            and r not in state.get("reverted", [])]
    out = {}
    for r in [r for r in olds if Path(f"evo/releases/{r}/nova_model_fp32.pt").exists() and can_think(r)][:BLEND_OLDS]:
        out[f"blend:{r}~{BLEND_SHARE}"] = {"blend": {"with": r, "a": BLEND_SHARE}, "steps": 0, "flags": {}}
    return out


def further_blend(state: dict) -> tuple[str, dict] | None:
    """4.11 (the Creator: "riaditeľ nesmie stáť"): a blend never judged on this champion - older champions deeper in
    the line than BLEND_OLDS, and the other shares. Cheap (no training), the judge decides as always."""
    champ = (state.get("champion") or {}).get("name", "")
    line = re.sub(r"-v\d+$", "", champ)
    olds = [r for r in reversed(state.get("releases", [])) if r != champ and re.sub(r"-v\d+$", "", r) == line
            and r not in state.get("reverted", []) and Path(f"evo/releases/{r}/nova_model_fp32.pt").exists() and can_think(r)][:BLEND_DEEP]
    if family_resting(state, "blend:"):
        return None                                       # 13.11: blends rest as one family
    tried = tried_on(state)
    for a in (BLEND_SHARE, *BLEND_SHARES_MORE):
        for r in olds:
            name = f"blend:{r}~{a}"
            if name not in tried:
                return name, {"blend": {"with": r, "a": a}, "steps": 0, "flags": {}, "author": "director-own",
                              "why": "nothing else left to try: an older champion's strengths blended in (never idle)"}
    return None


def all_recipes(state: dict) -> dict[str, dict]:
    """The built-in recipes plus the ones the director derived itself (and the blends with older champions)."""
    return {**RECIPES, **blend_recipes(state), **state.get("own_recipes", {})}


def mutate_recipe(name: str, recipe: dict, rng) -> tuple[str, dict] | None:
    """A variation of a recipe that just produced a champion: one knob turned (trial and error on its own method)."""
    if "flags" not in recipe or recipe.get("collective") or recipe.get("blend"):
        return None                                       # 4.11: hyp:blend:...~lr... trained nothing new (patch 159)
    if (recipe.get("surgery") or {}).get("op") in ("add_retrieval", "widen_query", "add_copy"):
        return None                                       # the block is there after a win: a second one is impossible
    new = {**recipe, "flags": dict(recipe["flags"]), "parent": name.split("~")[0]}
    knob = rng.choice(["lr", "lr", "steps"] if recipe.get("trainer") else ["lr", "lr", "steps", "bulk", "code"])
    up = rng.random() < 0.5
    if knob == "lr":
        v = float(new["flags"]["--lr"]) * (2.0 if up else 0.5)
        v = min(2e-4, max(5e-6, v))
        new["flags"]["--lr"] = f"{v:.1e}".replace("e-0", "e-")
        tag = f"lr{new['flags']['--lr']}"
    elif knob == "steps":
        new["steps"] = int(min(12000, max(2000, round(recipe["steps"] * (1.5 if up else 0.67), -2))))
        tag = f"steps{new['steps']}"
    elif knob == "bulk":
        v = min(0.98, max(0.5, float(new["flags"].get("--bulk-frac", "0.9")) + (0.07 if up else -0.1)))
        new["flags"]["--bulk-frac"] = f"{v:.2f}"
        tag = f"web{new['flags']['--bulk-frac']}"
    else:
        v = min(0.4, max(0.01, float(new["flags"].get("--code-frac", "0.03")) * (2.0 if up else 0.5)))
        new["flags"]["--code-frac"] = f"{v:.3f}".rstrip("0")
        tag = f"code{new['flags']['--code-frac']}"
    if new["flags"] == recipe["flags"] and new["steps"] == recipe["steps"]:
        return None
    return f"{new['parent']}~{tag}", new


def learn_from(state: dict, name: str, accepted: bool) -> str | None:
    """After an attempt: a winner gets a variation of itself; a home-made recipe that keeps losing is dropped."""
    import random

    own = state.setdefault("own_recipes", {})
    made = None
    # 20.11: the core's own practice (self:think-..., passed in as its own recipe) made v59 and was then looked up
    # here among the recipes - KeyError after the release, the attempt never written to the log; it is no recipe to vary
    if accepted and not name.startswith(("blend:", "self:")) and name in all_recipes(state):
        m = mutate_recipe(name, all_recipes(state)[name], random.Random(state["seed"] * 31 + state["attempts"]))
        if m and m[0] not in all_recipes(state):
            own[m[0]] = m[1]
            made = m[0]
    for n in list(own):
        st = state["recipes"].get(n)
        if st and st["runs"] >= 3.0 and st["gain"] <= 0:          # tried enough, never produced a champion
            del own[n]
    while len(own) > MAX_OWN_RECIPES:                              # keep the ones with the best record
        worst = min(own, key=lambda n: (recipe_stats(state, n)["gain"] / max(recipe_stats(state, n)["runs"], 0.2), n != made))
        del own[worst]
    return made


def tried_on(state: dict, champion: str | None = None) -> dict:
    """What was already tried on a champion and how it ended: {recipe: {"outcome", "gain", "time"}}."""
    return state.setdefault("tried", {}).setdefault(champion or state["champion"]["name"], {})


def remember(state: dict, champion: str, recipe: str, outcome: str, gain: float | None = None, now: float | None = None) -> None:
    tried_on(state, champion)[recipe] = {"outcome": outcome, "gain": gain, "time": time.time() if now is None else now}


RETIRE_RUNS = 3        # judged this often on one generation line ...
RETIRE_WORSE = 5.0     # ... never accepted, and on average this many abilities significantly worse: retired for the line


def line_of(name: str) -> str:
    return re.sub(r"-v\d+$", "", name or "")


def retired(state: dict, name: str) -> bool:
    """A kind of recipe that on this generation line cost abilities every time it was judged is left out for the line
    (the Creator 23.10: "všetko má smerovať k učeniu jadra" - 21.-23.10 the 40k-step text runs took 7 h of the card,
    were never accepted and cost 57 abilities). Kept in the state, logged once; a new generation line tries it again."""
    fam = name.split("~")[0]
    line = line_of(state["champion"]["name"])
    if fam in state.get("retired", {}).get(line, {}):
        return True                     # kept: the history holds only the last 200 attempts (28.10: continue came back)
    runs = [h for h in state.get("history", []) if (h.get("recipe") or "").split("~")[0] == fam
            and line_of(h.get("champion", "")) == line and "verdict" in h]
    if len(runs) < RETIRE_RUNS or any((h.get("verdict") or {}).get("accept") for h in runs):
        return False
    worse = sum(len((h.get("abilities") or {}).get("worse") or []) for h in runs) / len(runs)
    if worse < RETIRE_WORSE:
        return False
    done = state.setdefault("retired", {}).setdefault(line, {})
    if fam not in done:
        done[fam] = {"date": time.strftime("%Y-%m-%d %H:%M"), "runs": len(runs), "worse_mean": round(worse, 1)}
        log_event({"event": "recipe_retired", "line": line, "recipe": fam, "runs": len(runs), "worse_mean": round(worse, 1),
                   "why": "every judged run on this line cost abilities and none was accepted - its time goes to the core's learning"})
    return True


def champion_has_lookup(state: dict) -> bool:
    """Does the champion carry the lookup block (nova/core8.py Retrieval)? Read once per champion."""
    champ = state.get("champion") or {}
    if "lookup" not in champ:
        try:
            import torch

            ck = torch.load(champ["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
            champ["lookup"] = int(ck.get("config", {}).get("ret_layer", -1)) >= 0
        except Exception:
            return False
    return bool(champ["lookup"])


def champion_has_copy(state: dict) -> bool:
    """Does the champion carry the copy head (nova/core8.py CopyHead)? Read once per champion."""
    champ = state.get("champion") or {}
    if "copy" not in champ:
        try:
            import torch

            ck = torch.load(champ["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
            champ["copy"] = int(ck.get("config", {}).get("copy_dim", 0)) > 0
        except Exception:
            return False
    return bool(champ["copy"])


def made_champion_on_same_material(state: dict, name: str, recipe: dict) -> bool:
    """The champion came from this recipe family and its material has not changed since: the same rows on the core
    that already learned them (13.11: think-logic +0.07 % and hyp:think-logic +0.04 % on v57, nothing better)."""
    champ = state.get("champion") or {}
    made = (champ.get("polish") or [None])[-1]
    if not made or _family(made) != _family(name):
        return False
    f = Path(recipe["material"]) / "material.jsonl"
    return f.exists() and f.stat().st_mtime < float(champ.get("since") or 0)


def worth_trying(state: dict, name: str, recipe: dict, now: float) -> bool:
    """The same recipe on the same champion gives the same result: do not repeat what was rejected, stepped back
    after probation or is not possible for this core. A recipe that lives on new texts may come back after a while."""
    if recipe.get("needs_lookup") and not champion_has_lookup(state):
        return False                                      # nothing to train further without the lookup block
    if recipe.get("needs_material") and not (Path(recipe["material"]) / "material.jsonl").exists():
        return False                                      # 8.11: its material is made once on the server
    if (recipe.get("surgery") or {}).get("op") == "add_retrieval" and champion_has_lookup(state):
        return False                                      # it has the block already (5.11: rc 1 on every champion)
    if (recipe.get("surgery") or {}).get("op") == "add_copy" and champion_has_copy(state):
        return False
    if recipe.get("needs_material") and made_champion_on_same_material(state, name, recipe):
        return False                                      # 13.11: think-logic ran again on v57, from the same rows
    t = tried_on(state).get(name)
    if t and t["outcome"] in ("rejected", "reverted", "impossible"):
        return bool(recipe.get("fresh")) and t["outcome"] == "rejected" and now - t["time"] >= FRESH_RETRY_H * 3600
    if retired(state, name):
        return False
    if family_resting(state, name, now):
        return False
    if t:
        return True
    # not tried on this champion yet: a recipe that made the last two champions of this generation worse is left out
    line = re.sub(r"-v\d+$", "", state["champion"]["name"])
    before = [r for r in state.get("releases", []) if r != state["champion"]["name"] and re.sub(r"-v\d+$", "", r) == line
              and r not in state.get("reverted", [])]
    worse = 0
    for champion in reversed(before):
        past = state.get("tried", {}).get(champion, {}).get(name)
        if not past:
            continue
        if past["outcome"] == "impossible" or (past["outcome"] == "rejected" and (past.get("gain") or 0) <= 0):
            worse += 1
        else:
            break
        if worse >= 2:
            return bool(recipe.get("fresh")) and now - past["time"] >= FRESH_RETRY_H * 3600
    return True


def lesson_recipe(state: dict) -> str | None:
    """With no untried recipe left: a controlled test of what the attempts so far suggest (evo.engine.lessons).

    One setting of a recipe already judged on this champion is moved to the side that came with better results;
    everything else stays, so the verdict says something about that setting alone. A few per champion."""
    champion = state["champion"]["name"]
    done = state.setdefault("lesson_tests", {})
    if done.get(champion, 0) >= LESSON_TESTS:
        return None
    try:
        from evo.engine import lessons

        exps = lessons.experiments(lessons.observations(lessons.load_rows(LOG)))
        thr = lessons.threshold(lessons.repeat_noise(exps))
        made = lessons.suggest(exps, all_recipes(state), champion, set(tried_on(state)), thr)
    except Exception as exc:                    # the summary must never stop the loop
        log_event({"event": "lesson_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
        return None
    if not made or family_resting(state, made["name"]):
        return None
    state.setdefault("own_recipes", {})[made["name"]] = made["recipe"]
    done[champion] = done.get(champion, 0) + 1
    log_event({"event": "lesson", "champion": champion, **{k: made[k] for k in ("name", "setting", "from", "to", "base", "reason")}})
    return made["name"]


def experience_recipe(state: dict) -> str | None:
    """With no untried recipe and no lesson left to test: the combination of settings its own experience (a model of
    every judged attempt so far) expects to beat the champion with the best chance. A few per champion."""
    champion = state["champion"]["name"]
    done = state.setdefault("experience_tests", {})
    if done.get(champion, 0) >= EXPERIENCE_TESTS:
        return None
    try:
        from evo.engine import experience, lessons

        plain = {n: r for n, r in all_recipes(state).items()              # 4.11: its settings (web, code share)
                 if not r.get("trainer") and not r.get("blend") and not r.get("surgery")}   # mean nothing to these
        made = experience.propose(lessons.load_rows(LOG), plain, champion, set(tried_on(state)),
                                  seed=state.get("seed", 0) * 7 + state.get("attempts", 0))
    except Exception as exc:                    # the experience must never stop the loop
        log_event({"event": "experience_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
        return None
    if not made or family_resting(state, made["name"]):
        return None
    state.setdefault("own_recipes", {})[made["name"]] = made["recipe"]
    done[champion] = done.get(champion, 0) + 1
    log_event({"event": "experience", "champion": champion,
               **{k: made[k] for k in ("name", "settings", "predicted", "sd", "expected_improvement", "base", "experiments", "reason")}})
    return made["name"]


def available(state: dict, now: float | None = None, recipes: dict | None = None) -> list[str]:
    now = time.time() if now is None else now
    recipes = recipes or all_recipes(state)
    return [n for n in recipes if recipe_stats(state, n)["rest_until"] <= now and worth_trying(state, n, recipes[n], now)]


def lamps_summary(lam: dict) -> dict:
    """Patch 233: the three numbers of every fresh set (and the probe), without the item strings."""
    return {k: {x: v.get(x) for x in ("n", "sonda", "lampa_odpovedala", "lampa_sedi", "lampa_mlcala", "hybrid")}
            for k, v in (lam or {}).items()}


def class_lamps(state: dict, world, champ: dict, challenger: str, cls: str | None) -> dict:
    """Patch 234: the reading from the lamps of the champion (once per champion) and of the challenger, with the item
    strings the judge's gate compares. A failed measurement is passed on as an error - the gate then refuses."""
    try:
        cache = state.setdefault("lamps_champion_full", {})
        if champ["name"] not in cache:
            got = world.lamps(champ["checkpoint"])
            if got is None:
                return {"class": cls, "error": "meranie šampióna zlyhalo"}
            cache.clear()
            cache[champ["name"]] = got
        ch = world.lamps(challenger)
        if ch is None:
            return {"class": cls, "error": "meranie vyzývateľa zlyhalo"}
        return {"class": cls, "champion": cache[champ["name"]], "challenger": ch}
    except Exception as exc:
        return {"class": cls, "error": f"{type(exc).__name__}: {exc}"[:200]}


def lamps_beside(state: dict, world, champ: dict, challenger: str, rec: dict) -> None:
    """Patch 233 (the Creator 29.11 17:58): beside a judged attempt the reading from the lamps of the challenger and
    the champion (the champion's once per champion). Reported only - the verdict is already written and stays."""
    if not hasattr(world, "lamps"):
        return
    try:
        cache = state.setdefault("lamps_champion", {})
        if champ["name"] not in cache:
            got = world.lamps(champ["checkpoint"])
            if got is not None:
                cache.clear()
                cache[champ["name"]] = lamps_summary(got)
        ch = world.lamps(challenger)
        rec["lamps"] = {"champion": cache.get(champ["name"]), "challenger": lamps_summary(ch) if ch else None,
                        "decides": False}
    except Exception as exc:                       # a report must never stop the attempt
        rec["lamps"] = {"error": f"{type(exc).__name__}: {exc}"[:200], "decides": False}


def choose(state: dict, now: float | None = None, recipes: dict | None = None, exploration: float = 0.5) -> str | None:
    """Discounted UCB over the recipes: what produced champions is used more, everything is retried sometimes."""
    names = available(state, now, recipes)
    if not names:
        return None
    for n in names:
        if recipe_stats(state, n)["runs"] < 0.2:
            return n
    total = sum(recipe_stats(state, n)["runs"] for n in names) + 1
    last = [h["recipe"] for h in state["history"][-2:]]

    def ucb(n: str) -> float:
        s = recipe_stats(state, n)
        return s["gain"] / s["runs"] + exploration * math.sqrt(math.log(total + 1) / s["runs"]) - (0.5 if last.count(n) == 2 else 0)

    return max(names, key=ucb)


def record(state: dict, name: str, gain: float, failed: bool, now: float | None = None) -> None:
    now = time.time() if now is None else now
    for s in state["recipes"].values():
        s["runs"] *= DISCOUNT
        s["gain"] *= DISCOUNT
    s = recipe_stats(state, name)
    if failed:
        s["fails"] += 1
        if s["fails"] >= 2:
            s["rest_until"], s["fails"] = now + COOLDOWN_H * 3600, 0
    else:
        s["fails"] = 0
        s["runs"] += 1
        s["gain"] += max(0.0, gain)


def weakest_language(scores: dict | None) -> str:
    """Natural language with the highest held-out web loss (the champion's weakest side)."""
    lang = (scores or {}).get("web_by_language") or {}
    return max(lang, key=lang.get) if lang else "en"


# ------------------------------------------------------------------ the outside world (replaced in tests)

class World:
    """Everything the director does outside its own state. Tests use a fake one."""

    def __init__(self, dataset: Path, web_dir: Path = Path("data/bulk_val_v1")) -> None:
        self.dataset, self.web_dir = dataset, web_dir
        self.child: subprocess.Popen | None = None
        self.side: subprocess.Popen | None = None

    # --- processes
    def run(self, cmd: list[str], timeout_h: float, nice: int = 0) -> tuple[int | str, str]:
        full = (["nice", "-n", str(nice)] if nice else []) + cmd
        out = DIR / "last_run.out"
        with out.open("w") as f:
            self.child = subprocess.Popen(full, stdout=f, stderr=subprocess.STDOUT, text=True)
            try:
                rc: int | str = self.child.wait(timeout=timeout_h * 3600)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                try:
                    self.child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                rc = "timeout"
            finally:
                self.child = None
        text = out.read_text(errors="replace")
        return rc, text[-3000:]

    def start_side(self, cmd: list[str]) -> None:
        if self.side is None or self.side.poll() is not None:
            self.side = subprocess.Popen(["nice", "-n", "19"] + cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def wait_side(self, timeout_s: float = 2400) -> None:
        if self.side is not None and self.side.poll() is None:
            try:
                self.side.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.side.terminate()
        self.side = None

    def stop_children(self) -> None:
        for p in (self.child, self.side):
            if p is not None and p.poll() is None:
                p.terminate()

    # --- machine
    def karta_zamknuta(self) -> bool:
        """Patch 283/284b: zámok karty cyklu obnovy a rotácie skúšok."""
        return karta_zamknuta()

    def gpu_used_mb(self) -> int:
        """Megabytes of the graphics card held by OTHER processes. The director's own judging leaves a cache
        on the card; counting it made the director wait for itself (first night on the server)."""
        try:
            q = lambda what, kind: subprocess.run(["nvidia-smi", f"--query-{kind}={what}", "--format=csv,noheader,nounits"],  # noqa: E731
                                                  capture_output=True, text=True, timeout=30).stdout
            return others_mb(int(q("memory.used", "gpu").strip().splitlines()[0]), q("pid,used_memory", "compute-apps"), os.getpid())
        except Exception:
            return 0

    def release_gpu(self) -> None:
        """Give back what our own judging cached on the card."""
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def free_ram_gb(self) -> float:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 1e6
        except Exception:
            pass
        return 0.0

    def unload_teachers(self) -> None:
        try:
            from nova.gpu_guard import loaded_models, unload

            for m in loaded_models():
                unload(m)
        except Exception:
            pass

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def average(self, paths: list[str], out: Path) -> None:
        """Plain mean of the weights of several checkpoints."""
        import torch

        from evo.collective.ensemble import average_states

        cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
        ck = {k: v for k, v in cks[0].items() if k != "optimizer"}
        ck["model_state_dict"] = average_states([c["model_state_dict"] for c in cks])
        ck["kind"] = "average"
        torch.save(ck, out)

    def interpolate(self, champion: str, trained: str, a: float, out: Path) -> None:
        """w = a * trained + (1 - a) * champion, tensor by tensor (WiSE-FT; drive strategy "intense", 1.11)."""
        import torch

        cc = torch.load(champion, map_location="cpu", weights_only=False)
        c = cc["model_state_dict"]
        n = torch.load(trained, map_location="cpu", weights_only=False)
        o_keys, c_keys = set(n["model_state_dict"]), set(c)
        if o_keys - c_keys:
            raise ValueError("different structure (the other one has a block the champion has not) - no blend")
        if c_keys - o_keys:
            # 4.11: an older champion without the lookup block - the shared weights are blended, the champion's own
            # lookup block (and its structure) stays as it is
            ck = {k: v for k, v in cc.items() if k != "optimizer"}
            o = n["model_state_dict"]
            ck["model_state_dict"] = {k: (a * o[k].float() + (1 - a) * v.float()).to(v.dtype)
                                      if torch.is_floating_point(v) and k in o and o[k].shape == v.shape else v
                                      for k, v in c.items()}
            ck["kind"] = f"interpolation a={a} (lookup block kept)"
            torch.save(ck, out)
            return
        ck = {k: v for k, v in n.items() if k != "optimizer"}
        ck["model_state_dict"] = {k: (a * v.float() + (1 - a) * c[k].float()).to(v.dtype)
                                  if torch.is_floating_point(v) and k in c and c[k].shape == v.shape else v
                                  for k, v in n["model_state_dict"].items()}
        ck["kind"] = f"interpolation a={a}"
        torch.save(ck, out)

    # --- judging and releasing
    def scores(self, checkpoint: str) -> dict:
        """Numbers for the report and for choosing the weak language."""
        from evo.engine import judge

        sets = judge.held_out_sets(self.dataset, self.web_dir)
        s = judge.score(checkpoint, sets, str(self.dataset / "tokenizer.json"))
        out = {k: round(float(v.mean()), 4) for k, v in s["seq"].items()}
        web = s["seq"].get("web")
        if web is not None and len(web) % 4 == 0:
            n = len(web) // 4
            out["web_by_language"] = {l: round(float(web[i * n:(i + 1) * n].mean()), 4) for i, l in enumerate(("sk", "cs", "pl", "en"))}
        out.update({"code": len(s["code"] or []), "creator": s["creator"], "params": s.get("params")})
        try:
            import torch

            from nova import surgery

            out["genome"] = surgery.genome(torch.load(checkpoint, map_location="cpu", weights_only=False))
        except Exception:
            pass
        return out

    def code_solved(self, checkpoint: str) -> list[str] | None:
        """Keys of the exam tasks the core solves (from the judge's cache), for finding its weakest code level."""
        try:
            from evo.engine import judge

            sets = judge.held_out_sets(self.dataset, self.web_dir)
            return list(judge.score(checkpoint, sets, str(self.dataset / "tokenizer.json"))["code"] or [])
        except Exception:
            return None

    def judge(self, champion: str, challenger: str, abilities: dict | None = None, lamps: dict | None = None) -> dict:
        from evo.engine import judge

        return judge.judge(champion, challenger, self.dataset, self.web_dir, abilities=abilities, lamps=lamps)

    def judge_staged(self, champion: str, challenger: str, abilities_fn, lamps: dict | None = None) -> dict:
        from evo.engine import judge

        return judge.judge_staged(champion, challenger, self.dataset, abilities_fn, self.web_dir, lamps=lamps)

    def core_rank(self, checkpoint: str, problem: dict, diag: dict, allowed: list[str]) -> list[tuple[str, float]]:
        """The core itself ranks the possible causes of its weakness (structured questions; CPU, a few seconds)."""
        import torch

        from evo.engine import initiative
        from nova.generate import load_checkpoint_model
        from nova.tokenizer import NovaTokenizer

        torch.set_num_threads(4)
        model, _ = load_checkpoint_model(checkpoint)
        tok = NovaTokenizer.load(self.dataset / "tokenizer.json")
        try:
            return initiative.core_choice(model.float().eval(), tok, problem, diag, allowed, device="cpu")
        finally:
            del model

    def abilities(self, checkpoint: str, name: str, role: str = "challenger", sample: str = "select") -> dict | None:
        """The abilities suite (evo.engine.abilities) on a core, in its own process; None if it could not run.
        sample "confirm": the reserved items no decision ever uses (they only confirm a result)."""
        out = DIR / f"abilities-{role}-{sample}.json"
        out.unlink(missing_ok=True)
        cmd = [PY, "-m", "evo.engine.abilities", "measure", checkpoint, "--name", name, "--role", role,
               "--sample", sample, "--tokenizer", str(self.dataset / "tokenizer.json"), "--out", str(out)]
        rc, tail = self.run(cmd, timeout_h=1.0)
        if (rc != 0 or not out.exists()) and "out of memory" in str(tail).lower():
            # a big core on a full card (17.10: 88M after its polish): free the card and try once more with the
            # allocator that fragments less, then on the CPU - slower, but the judge gets its measurement
            self.release_gpu()
            self.sleep(60)
            rc, tail = self.run(["env", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"] + cmd, timeout_h=1.0)
            if (rc != 0 or not out.exists()) and "out of memory" in str(tail).lower():
                rc, tail = self.run(["env", "CUDA_VISIBLE_DEVICES="] + cmd, timeout_h=3.0)
        if rc != 0 or not out.exists():
            log_event({"event": "abilities_error", "checkpoint": checkpoint, "tail": str(tail)[-300:]})
            return None
        return json.loads(out.read_text(encoding="utf-8"))

    def shadow_measure(self, checkpoint: str, metrics: list[str]) -> dict | None:
        """Patch 218: only these metrics on the replicate sample, not recorded in the board history (the shadow)."""
        out = DIR / "abilities-shadow.json"
        out.unlink(missing_ok=True)
        cmd = [PY, "-m", "evo.engine.abilities", "measure", checkpoint, "--name", "shadow", "--sample", "replicate",
               "--only", ",".join(metrics), "--no-record", "--tokenizer", str(self.dataset / "tokenizer.json"), "--out", str(out)]
        rc, tail = self.run(cmd, timeout_h=1.0)
        if rc != 0 or not out.exists():
            log_event({"event": "shadow_measure_error", "checkpoint": checkpoint, "tail": str(tail)[-300:]})
            return None
        return json.loads(out.read_text(encoding="utf-8"))

    def transfer(self, checkpoint: str) -> dict | None:
        """Patch 219: thinking on kinds never practised with it (reported, never judged)."""
        out = DIR / "transfer.json"
        out.unlink(missing_ok=True)
        cmd = [PY, "-m", "evo.engine.abilities", "transfer", checkpoint, "--tokenizer", str(self.dataset / "tokenizer.json"),
               "--out", str(out)]
        rc, tail = self.run(cmd, timeout_h=0.7)
        if rc != 0 or not out.exists():
            log_event({"event": "transfer_error", "checkpoint": checkpoint, "tail": str(tail)[-300:]})
            return None
        return json.loads(out.read_text(encoding="utf-8"))

    def probe(self, checkpoint: str, cls: str, policy: dict | None = None) -> dict | None:
        """Patch 224: the probe of one class of errors on a core (its own items, never the judge's); None on failure."""
        out = DIR / "probe.json"
        out.unlink(missing_ok=True)
        cmd = [PY, "-m", "evo.engine.abilities", "probe", checkpoint, "--cls", cls, "--tokenizer",
               str(self.dataset / "tokenizer.json"), "--out", str(out)]
        if policy:
            pf = DIR / "probe-policy.json"
            pf.write_text(json.dumps(policy, ensure_ascii=False), encoding="utf-8")
            cmd += ["--policy", str(pf)]
        lam = Path(str(out) + ".lamps.json")
        lam.unlink(missing_ok=True)
        rc, tail = self.run(cmd, timeout_h=1.0)
        if rc != 0 or not out.exists():
            log_event({"event": "probe_error", "checkpoint": checkpoint, "class": cls, "tail": str(tail)[-300:]})
            return None
        if lam.exists():                                  # patch 233: beside every probe, deciding nothing
            log_event({"event": "probe_lamps", "checkpoint": checkpoint, "class": cls,
                       "lamps": lamps_summary(json.loads(lam.read_text(encoding="utf-8")))})
        return json.loads(out.read_text(encoding="utf-8"))

    def lamps(self, checkpoint: str) -> dict | None:
        """Patch 233: the reading from the lamps on its fresh sets; None on failure. Reported, deciding nothing."""
        out = DIR / "lamps.json"
        out.unlink(missing_ok=True)
        rc, tail = self.run([PY, "-m", "evo.engine.abilities", "lamps", checkpoint, "--tokenizer",
                             str(self.dataset / "tokenizer.json"), "--out", str(out)], timeout_h=0.5)
        if rc != 0 or not out.exists():
            log_event({"event": "lamps_error", "checkpoint": checkpoint, "tail": str(tail)[-300:]})
            return None
        return json.loads(out.read_text(encoding="utf-8"))

    def gate(self, checkpoint: str, cap: int | None = None) -> dict | None:
        """Patch 209: the curriculum's gate (its own conflict items, never the judge's) on a core; None on failure.
        cap (patch 210): another thinking budget than the judge's - a diagnostic only."""
        out = DIR / "gate.json"
        out.unlink(missing_ok=True)
        cmd = [PY, "-m", "evo.engine.abilities", "gate", checkpoint, "--tokenizer", str(self.dataset / "tokenizer.json"),
               "--out", str(out)] + (["--cap", str(cap)] if cap else [])
        rc, tail = self.run(cmd, timeout_h=0.7)
        if rc != 0 or not out.exists():
            log_event({"event": "gate_error", "checkpoint": checkpoint, "tail": str(tail)[-300:]})
            return None
        return json.loads(out.read_text(encoding="utf-8"))

    def identity(self, checkpoint: str) -> dict | None:
        """The identity test of a new core (None if it could not be run: the judge still decides)."""
        try:
            from evo.engine import identity

            return identity.check_checkpoint(checkpoint)
        except Exception as exc:
            log_event({"event": "identity_error", "checkpoint": checkpoint, "error": f"{type(exc).__name__}: {exc}"[:300]})
            return None

    def release_name(self, champion_name: str, params: int | None = None) -> str:
        return free_release_name(champion_name, params=params)

    def surgery(self, checkpoint: str, op: dict, out: Path, seed: int) -> str | None:
        """Edit the champion's structure in place (exact copy at first); None if the change is not possible."""
        import torch

        from evo.engine import constitution
        from nova import surgery

        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        new = surgery.apply(ck, op, max_parameters=int(constitution.load().get("max_parameters", 0)) or None, seed=seed)
        if new is None:
            return None
        torch.save(new, out)
        return str(out)

    def probation(self, previous: str, new: str, index: int, per_lang: int = 400) -> dict:
        """A released champion against its predecessor on web text that no decision has used (a fresh window each time)."""
        import numpy as np

        from evo.collective.node import load_node
        from evo.collective.stats import paired_bootstrap, seq_loss
        import torch

        rows = []
        for name in ("sk", "cs", "pl", "en"):
            files = sorted(self.web_dir.glob(f"{name}-*.npy"))
            if files:
                data = np.load(files[0], mmap_mode="r")
                start = 2000 + per_lang * (index % max(1, (len(data) - 2000) // per_lang))
                rows.append(np.asarray(data[start:start + per_lang]))
        if not rows:
            return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
        seqs = np.concatenate(rows)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = str(self.dataset / "tokenizer.json")
        a = seq_loss(load_node("previous", previous, tok, "", device), seqs)
        b = seq_loss(load_node("new", new, tok, "", device), seqs)
        return paired_bootstrap(a, b)

    def teacher_rank(self, problem: dict, diag: dict, allowed: list[str]) -> dict:
        """The DeepSeek teacher picks the likeliest cause of a weakness (through the learning browser, logged)."""
        from evo.learning import teacher_deepseek
        from nova.deepseek_web import ask_once

        return teacher_deepseek.propose(ask_once, problem, diag, allowed)

    def teacher_hypothesis(self, context: dict, bases: list[str], only: str | None = None) -> dict:
        """A local teacher model (llama.cpp router on this server, HYP_TEACHERS in order) proposes a new training when
        the director has no hypothesis left. Every question and answer is logged; the card is given back afterwards."""
        from evo.learning import teacher_deepseek
        from evo.learning.teacher_registry import TeacherClient, TeacherRegistry

        reg, errors = TeacherRegistry.load(), []
        log = Path("data/teacher_local/qa.jsonl")
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            for name, timeout in HYP_TEACHERS:
                if only is not None and name != only:
                    continue
                if name not in reg.teachers or not reg.teachers[name].enabled:
                    errors.append(f"{name}: not enabled")
                    continue
                client = TeacherClient(reg, name, timeout=timeout)

                def ask(question: str, purpose: str, client=client, name=name) -> str:
                    # "/no_think": a direct answer (24.10: Qwen3.8-27B spent all 3000 tokens thinking and gave no answer);
                    # if a model still answers only in its reasoning, the JSON is looked for there
                    content, reasoning = client.chat_full([{"role": "user", "content": question + "\n/no_think"}],
                                                          temperature=0.4, max_tokens=HYP_MAX_TOKENS)
                    answer = content if content.strip() else reasoning
                    with log.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "teacher": name, "purpose": purpose,
                                            "question": question, "answer": answer}, ensure_ascii=False) + "\n")
                    return answer
                try:
                    h = teacher_deepseek.hypothesize(ask, context, bases)
                    return {**h, "author": f"teacher-{name}"}
                except Exception as exc:
                    errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:150]}")
        finally:
            self.unload_teachers()                  # the card belongs to the training that follows
        raise RuntimeError("; ".join(errors) or "no local teacher")

    def teacher_tasks(self, out: Path, n: int, max_requests: int, pattern: dict | None = None, seed: int = 0) -> dict:
        """The DeepSeek teacher writes practice tasks; the external checker keeps the good ones (CPU and the browser)."""
        from evo.learning import teacher_deepseek
        from nova.deepseek_web import ask_once

        return teacher_deepseek.write_and_save(ask_once, Path(out), n, max_requests, pattern, seed)

    def selfwrite(self, checkpoint: str, out: Path, n: int, max_tries: int) -> dict | None:
        """The core writes its own tasks (evo.learning.selfwrite); the summary it wrote, or None."""
        cmd = [PY, "-m", "evo.learning.selfwrite", checkpoint, "--tokenizer", str(self.dataset / "tokenizer.json"),
               "--n", str(n), "--max-tries", str(max_tries), "--out", str(out), "--corrections", str(SELF_CORRECTIONS)]
        self.release_gpu()
        rc, tail = self.run(["env", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"] + cmd, timeout_h=2.0)
        if rc != 0 and "out of memory" in str(tail).lower():      # 21.10: OOM right after the probation of a big core
            rc, tail = self.run(["env", "CUDA_VISIBLE_DEVICES="] + cmd + ["--device", "cpu"], timeout_h=4.0)
        f = Path(out) / "summary.json"
        if rc == 0 and f.exists():
            return json.loads(f.read_text())
        return {"error": f"rc {rc}: {tail[-300:]}"}

    def release(self, name: str, checkpoint: str) -> str | None:
        """Freeze the accepted challenger; returns the released full-precision weights (or None)."""
        rc, tail = self.run([PY, "-m", "evo.engine.release", "--name", name, "--candidates", checkpoint, "--only-candidates",
                             "--web-val-dir", str(self.web_dir)], timeout_h=0.5)
        out = Path("evo/releases") / name / "nova_model_fp32.pt"
        if rc != 0 or not out.exists():
            log_event({"event": "release_failed", "name": name, "rc": rc, "tail": tail[-400:]})
            return None
        rel = out.parent
        small = [str(rel / f) for f in ("MODEL.json", "SHA256SUMS", "tokenizer.json", "blocks_scan.py", "model_scan.py", "config.py", "core8.py")]
        if (rel / "nova_model.pt").stat().st_size < 95e6:        # GitHub refuses files of 100 MB and more
            small.append(str(rel / "nova_model.pt"))
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        subprocess.run(["git", "add", "-f"] + [f for f in small if Path(f).exists()], env=env)
        subprocess.run(["git", "add", "-f", str(STATE), str(LOG), str(REPORT), "evo/ledger.jsonl"], env=env, capture_output=True)
        subprocess.run(["git", "commit", "-qm", f"Director: release {name} (accepted by the judge)"], env=env)
        subprocess.run(["git", "tag", "-a", name.lower(), "-m", f"{name}: released by the director"], env=env, capture_output=True)
        # pushed in the background: a slow or failing push must never cost an accepted release (17.10: NOVA8-53M-v9 was
        # released, the push timed out after 10 min and the exception threw the acceptance away - v8 stayed champion)
        try:
            subprocess.Popen(["bash", "-c", f"timeout 3600 git push -q origin master; timeout 1200 git push -q origin {name.lower()}"],
                             env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except Exception as exc:
            log_event({"event": "push_failed", "name": name, "error": f"{type(exc).__name__}: {exc}"[:200]})
        tar = Path.home() / "nova-evo-backups" / "releases" / f"{name}.tar.gz"
        if tar.exists() and OUTBOX.exists():                      # a copy for the Creator's PC, offered for 20 minutes
            dst = OUTBOX / f"release-{name}.tar.gz"
            subprocess.run(["cp", str(tar), str(dst)])
            subprocess.run(["bash", "-c", f"cd '{tar.parent}' && sha256sum '{tar.name}' > '{OUTBOX}/release-{name}.sha256'"])
            subprocess.Popen(["bash", "-c", f"sleep 1200; rm -f '{dst}'"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return str(out)


def halt(state: dict, reason: str) -> None:
    """The constitution does not hold: stop everything, release nothing, wait for the Creator."""
    state["halted"] = {"reason": reason, "date": time.strftime("%Y-%m-%d %H:%M")}
    state["current"] = None
    STOP.parent.mkdir(parents=True, exist_ok=True)
    STOP.write_text(f"constitution: {reason}\n")
    save_state(state)
    log_event({"event": "halted", "reason": reason})


def _broken(exc: Exception) -> bool:
    return type(exc).__name__ == "ConstitutionError"


# ------------------------------------------------------------------ one attempt

def train_command(recipe: dict, champion: str, out: Path, seed: int, weak: str, steps: int | None = None,
                  trained: dict | None = None, memory: list[str] | None = None) -> list[str]:
    """`trained`: how the champion itself was trained (compiled, on running text) - an attempt keeps to it."""
    n = steps or recipe["steps"]
    cmd = [PY, "-m", "evo.engine.long_train", "--init", champion, "--out-checkpoint", str(out), "--steps", str(n),
           "--seed", str(seed), "--max-hours", str(round(n / 9000 + 0.3, 2))] + TRAIN_COMMON
    for k, v in recipe["flags"].items():
        cmd += [k, weak if v == "WEAK" else v]
    trained = trained or {}
    if trained.get("compile"):
        cmd += ["--compile"]
    if trained.get("carry"):
        cmd += ["--carry", str(trained["carry"])] + (["--carry-share", str(trained["carry_share"])] if trained.get("carry_share") else [])
    if trained.get("batch_size"):
        cmd += ["--batch-size", str(trained["batch_size"])]       # a bigger core may not fit the card at the usual batch
    return cmd + list(memory or [])


def retrieval_command(recipe: dict, init: str, out: Path, seed: int, steps: int | None = None) -> list[str]:
    """The lookup block learns alone (recipe "memory-lookup", 4.11)."""
    return [PY, "-m", "evo.learning.retrieval_train", "--init", init, "--out", str(out), "--steps",
            str(steps or recipe["steps"]), "--lr", str(recipe.get("flags", {}).get("--lr", "1e-3")), "--seed", str(seed),
            "--aux", str(recipe.get("aux", 1.0)), "--forms", str(recipe.get("forms", "train")),
            "--keep", str(recipe.get("keep", 0.0)), "--qbias-lr", str(recipe.get("qbias_lr", 0.0))]


def package_command(recipe: dict, init: str, out: Path, seed: int, steps: int | None = None) -> list[str]:
    """Only low-rank packages learn on the practice material, merged into the weights (drive strategy "package", 6.11)."""
    return [PY, "-m", "evo.learning.package_train", "--init", init, "--out", str(out), "--material", recipe["material"],
            "--steps", str(steps or recipe["steps"]), "--lr", str(recipe.get("flags", {}).get("--lr", "1e-4")),
            "--rank", str(recipe.get("package", 16)), "--seed", str(seed)] \
        + (["--agem-memory", recipe["agem_memory"], "--agem-batch", str(recipe.get("agem_batch", 8))]
           if recipe.get("agem_memory") else []) \
        + (["--last-blocks", str(recipe["last_blocks"])] if recipe.get("last_blocks") else []) \
        + (["--blocks", ",".join(str(int(b)) for b in recipe["blocks"])] if recipe.get("blocks") else [])


def copy_command(recipe: dict, init: str, out: Path, seed: int, steps: int | None = None) -> list[str]:
    """The copy head learns alone (recipe "copy-head", 5.11)."""
    return [PY, "-m", "evo.learning.copy_train", "--init", init, "--out", str(out), "--steps",
            str(steps or recipe["steps"]), "--lr", str(recipe.get("flags", {}).get("--lr", "1e-3")), "--seed", str(seed)]


def collective_challenger(run_dir: Path, base: str) -> str | None:
    """The core the nodes adopted (None if they kept the base)."""
    f = run_dir / "report.json"
    if not f.exists():
        return None
    bases = [r.get("base") for r in json.loads(f.read_text()).get("node_reports", {}).values() if r.get("base")]
    core = max(set(bases), key=bases.count) if bases else None
    return core if core and core != base and Path(core).exists() else None


REMOTE_TEACHER = "Itera-Qwen3.8-27B"


def side_teacher() -> str:
    """8.11 (the Creator: "využime ho čo najviac"): the teacher texts come from the free remote teacher while it is on
    (no card, no router swap); otherwise from the local one."""
    try:
        from evo.learning.teacher_registry import TeacherRegistry

        t = TeacherRegistry.load().teachers.get(REMOTE_TEACHER)
        if t is not None and t.enabled:
            return REMOTE_TEACHER
    except Exception:
        pass
    return TEACHER


def side_command(state: dict, world: World) -> list[str] | None:
    """CPU work next to a training run: teacher texts for the weak language, else the next web batch."""
    weak = weakest_language(state["champion"].get("scores"))
    if world.free_ram_gb() >= SIDE_RAM_GB:
        state["seed"] += 1
        return [PY, "-m", "evo.learning.teacher_corpus", "--teachers", side_teacher(), "--per-task", "4", "--max-minutes", "25",
                "--seed", str(state["seed"]), "--langs", f"{weak},py,rs", "--new-topics", "12"]
    return [PY, "-m", "evo.corpus.bulk_web", "--mchars", "sk=40,cs=25,pl=25,en=40", "--max-gb", "24"]


# ------------------------------------------------------------------ abilities: never content with getting worse

def _ability_rules() -> dict:
    try:
        from evo.engine import constitution

        return constitution.load().get("abilities") or {}
    except Exception:
        return {}


def ensure_champion_board(state: dict, world: World) -> dict | None:
    """The champion's abilities, measured once per champion (kept in evo/director/abilities.jsonl)."""
    from evo.engine import abilities

    champ = state["champion"]
    board = abilities.board_of(champ["name"])
    # 12.11: a champion measured before the judge had conflict after thinking (THINK) is measured once more
    # 13.11: and once more when a further thinking metric is added (deduction after thinking)
    tag = champ["name"] if len(abilities.THINK_METRICS) == 1 else f"{champ['name']}@{len(abilities.THINK_METRICS)}"
    again = (board is not None and any(m not in board for m in abilities.THINK_METRICS)
             and tag not in state.get("think_remeasured", []))
    if (board is None or again) and hasattr(world, "abilities"):
        if again:                                   # once only (a tokenizer without thinking tokens gives no THINK)
            state.setdefault("think_remeasured", []).append(tag)
        fresh = world.abilities(champ["checkpoint"], champ["name"], role="champion")
        board = fresh if fresh is not None else board          # a failed measurement keeps the board it had
        if fresh is not None:
            log_event({"event": "abilities", "champion": champ["name"], "scores": {k: v["accuracy"] for k, v in board.items()}})
    return board


def depth_history(state: dict, name: str, depth: dict | None) -> dict | None:
    """Patch 209: every champion's contradiction by depth (and its steps) in the history; a depth more than 0.03 below
    the champion before is a varovanie_hlbka. Observation only - the judge decided already."""
    if not depth or not depth.get("after"):
        return None
    after, before = depth["after"], depth.get("by_depth") or {}
    row = {"verzia": name, "date": time.strftime("%Y-%m-%d %H:%M")}
    warn = []
    pb, pa = depth.get("parts") or {}, after.get("parts") or {}
    for d, key in ((0, "plytke"), (1, "hlbka_1"), (2, "hlbka_2"), (3, "hlbka_3")):
        a = (after.get("by_depth") or {}).get(d) or (after.get("by_depth") or {}).get(str(d)) or {}
        b = before.get(d) or before.get(str(d)) or {}
        row[key] = a.get("accuracy")
        # patch 210 (the Creator): 0.03 is under the noise of ~120 items - the warning needs McNemar on the same items
        t = _one_sided_worse(pb.get(d) or pb.get(str(d)), pa.get(d) or pa.get(str(d)))
        if t is not None:
            if t["p_worse"] < 0.05:
                warn.append(key)
        elif a.get("accuracy") is not None and b.get("accuracy") is not None and b["accuracy"] - a["accuracy"] > 0.03:
            warn.append(key)                    # no item strings (an old board): the fixed bound
    row["medzikroky"] = after.get("uspesnost_kombinovana") if "uspesnost_kombinovana" in after else "nedostupne"
    if warn:
        row["varovanie_hlbka"] = warn
    state.setdefault("depth_history", []).append(row)
    log_event({"event": "champion_depth", **row})
    return row


def keep_ability_metrics(rec: dict, cmp: dict) -> None:
    """Patch 208: every ability's accuracy before and after (for the hypothesis' refutation) and the depths of the
    contradiction (shallow / deep - reported, not judged)."""
    rec["ability_metrics"] = {k: [r["before"], r["after"]] for k, r in (cmp.get("metrics") or {}).items()}
    if cmp.get("depth"):
        rec["conflict_depth"] = cmp["depth"]


def ability_compare(state: dict, world: World, challenger: str) -> dict | None:
    """The challenger against the champion, item by item on the whole abilities suite."""
    from evo.engine import abilities

    before = ensure_champion_board(state, world)
    if before is None:
        return None
    after = world.abilities(challenger, f"challenger-{state['attempts'] + 1}", role="challenger")
    if after is None:
        return None
    state["_last_board"] = after
    cmp = abilities.compare(before, after)
    if cmp.get("preference_shift"):
        log_event({"event": "abilities_preference_shift", "champion": state["champion"]["name"], "shifts": cmp["preference_shift"]})
    out = writing_exit(state, replicate(state, world, challenger, cmp))
    try:
        out = {**out, "depth": abilities.depth_report(before, after)}   # patch 208: reported, not judged
    except Exception:
        pass
    slide = abilities.drift(abilities.load(), before, after)         # the Creator 12.11: no deeper slide below the best
    if slide:
        out = {**out, "worse": list(out.get("worse", [])) + [d["metric"] for d in slide if d["metric"] not in out.get("worse", [])],
               "drift": slide}
        log_event({"event": "abilities_drift", "champion": state["champion"]["name"], "drift": slide})
    return out


WRITE_EXIT = 50       # the Creator 7.11: if writing has not got better in this many judged attempts, it is withdrawn


def writing_exit(state: dict, cmp: dict) -> dict:
    """The writing ability counts while it may still pay off: every judged attempt without a (replicated) better
    writing is counted; after WRITE_EXIT of them before the first improvement it is withdrawn from the decisions
    (still measured and shown; the Creator decides whether it comes back)."""
    from evo.engine import abilities

    W = abilities.WRITING
    if W not in (cmp.get("metrics") or {}):
        return cmp
    w = state.setdefault("writing", {"judged": 0, "improved": None, "withdrawn": None})
    if w.get("withdrawn"):
        return {**cmp, "better": [k for k in cmp.get("better", []) if k != W],
                "worse": [k for k in cmp.get("worse", []) if k != W], "writing_withdrawn": True}
    if W in cmp.get("better", []):
        if not w.get("improved"):
            w["improved"] = time.strftime("%Y-%m-%d %H:%M")
            log_event({"event": "writing_improved", "champion": state["champion"]["name"], "judged": w["judged"],
                       "metric": (cmp.get("metrics") or {}).get(W)})
    elif not w.get("improved"):
        w["judged"] = w.get("judged", 0) + 1
        if w["judged"] >= WRITE_EXIT:
            w["withdrawn"] = time.strftime("%Y-%m-%d %H:%M")
            log_event({"event": "writing_withdrawn", "judged": w["judged"],
                       "note": f"no better writing in {WRITE_EXIT} judged attempts - withdrawn from the decisions (the Creator 7.11)"})
    return cmp


def replicate(state: dict, world: World, challenger: str, cmp: dict) -> dict:
    """A change of an ability counts only if a second, independent sample shows it too (the Creator 22.10): champion
    and challenger once more on the replicate items (1000-1199) - what is not significant in the same direction there
    is dropped from better/worse (and logged). Without a measurement nothing is dropped (the judge stays as strict)."""
    from evo.engine import abilities

    flagged = list(cmp.get("better", [])) + list(cmp.get("worse", []))
    if not flagged or not hasattr(world, "abilities"):
        return cmp
    champ = state["champion"]
    try:
        base = abilities.board_of(champ["name"], role="replicate")
        if base is None or any(k not in base for k in flagged):      # 12.11: measured before a metric existed
            base = world.abilities(champ["checkpoint"], champ["name"], role="replicate", sample="replicate")
        rep = world.abilities(challenger, f"challenger-{state['attempts'] + 1}", role="replicate", sample="replicate")
    except TypeError:                                         # a world without replicate samples
        return cmp
    if not base or not rep:
        return cmp
    from evo.learning.skills import holm, mcnemar

    rows = {}
    for k in flagged:
        a, b = (base.get(k) or {}).get("correct"), (rep.get(k) or {}).get("correct")
        if a and b and len(a) == len(b):
            rows[k] = mcnemar(a, b)
    sig = holm({k: r["p"] for k, r in rows.items()}, 0.05) if rows else {}
    keep = lambda k, up: sig.get(k) and ((rows[k]["only_b"] > rows[k]["only_a"]) == up)
    out = {**cmp, "better": [k for k in cmp.get("better", []) if keep(k, True)],
           "worse": [k for k in cmp.get("worse", []) if keep(k, False)]}
    out["unreplicated"] = [k for k in flagged if k not in out["better"] + out["worse"]]
    out["replicate"] = {k: {"before": base[k]["accuracy"], "after": rep[k]["accuracy"], "p": round(rows[k]["p"], 4)}
                        for k in rows}
    if out["unreplicated"]:
        log_event({"event": "abilities_unreplicated", "champion": champ["name"], "metrics": out["unreplicated"],
                   "replicate": out["replicate"]})
    return out


def ability_tolerance_loss(v: dict) -> float:
    """The text tolerance of a new ability in loss units (for the probation of such a champion)."""
    tol = float(_ability_rules().get("text_tolerance_pct", 0.0))
    web = (v.get("sets") or {}).get("web", {}).get("before")
    return round(tol / 100 * float(web), 4) if web else 0.0


def text_anchor_check(state: dict, v: dict) -> dict:
    """A new ability may cost a little text - but not a little every time: the text of the champion accepted on text
    last is the anchor, and a champion accepted for an ability may not drift further from it than the tolerance."""
    sets = v.get("sets") or {}
    if not sets.get("dataset") or not sets.get("web"):
        return v
    mean_after = (sets["dataset"]["after"] + sets["web"]["after"]) / 2
    if v.get("accept") and v.get("path") == "abilities":
        anchor = state.setdefault("text_anchor", (sets["dataset"]["before"] + sets["web"]["before"]) / 2)
        tol = float(_ability_rules().get("text_tolerance_pct", 0.0))
        if mean_after > anchor * (1 + tol / 100):
            v = {**v, "accept": False, "reasons": [f"text drifted {100 * (mean_after / anchor - 1):.2f} % from the last text champion "
                                                    f"(the tolerance for new abilities is {tol} % in total, not per step)"]}
    elif v.get("accept"):
        state["text_anchor"] = mean_after
    return v


def keep_board(state: dict, name: str, checkpoint: str) -> None:
    """The released challenger's abilities become the new champion's (measured already, no second run)."""
    board = state.get("_last_board")
    if board is None:
        return
    from evo.engine import abilities

    abilities.record(name, checkpoint, board, role="champion")


def ensure_confirm_board(state: dict, world: World) -> dict | None:
    """The champion on the confirmation sample (reserved items no decision ever looks at), once per champion."""
    from evo.engine import abilities

    champ = state["champion"]
    board = abilities.board_of(champ["name"], role="confirm")
    if board is None and hasattr(world, "abilities"):
        try:
            board = world.abilities(champ["checkpoint"], champ["name"], role="confirm", sample="confirm")
        except TypeError:                                  # a world without confirmation samples
            board = None
    return board


LOGIC = ("skills/ordering/", "skills/logic-if/", "skills/deduction/", "skills/chain/", "skills/flaw/", "skills/conflict/", "rulelab/")
# while a generation trains, the card is shared (the Creator 16.10: "striedať logika, jadro, vylepšenia, cvičenia"):
# after every training segment one practice attempt on the champion, in turn - logic, the core's own proposal,
# the other skills - then the generation goes on
ROTATION = ("logic", "core", "self", "teacher", "practice", "text")
SELF_TASKS, SELF_TRIES, SELF_MIN = 600, 8000, 150   # the core's own tasks: wanted, the most it may write, the least that counts
# 6.11 (the Creator: "nechaj ho spraviť, nech to zapíše, potom mu to oprav a pošli. nastav počet úloh a po balíčkoch"):
# 4000 written tasks a champion (~25 min of the card), at most 1500 refused ones repaired and given back as pairs
SELF_TRIES = 4000
SELF_CORRECTIONS = 1500
# the DeepSeek teacher (the Creator 22.10): tasks it writes (checked like the core's own), questions per champion, pause
# after the site or the browser failed; the authors of proposals take turns: programmed -> core -> teacher -> ...
TEACHER_TASKS, TEACHER_REQUESTS, TEACHER_PAUSE_H = 400, 30, 6.0
# The Creator 24.10: the DeepSeek web teacher is paused (its site noticed the training); the director's hypotheses come
# from the local teacher models on this server instead (tried in this order, with a timeout in seconds each)
DEEPSEEK_WEB = False
# 7.11: the router holds one model at a time (--models-max 1) and the side work (teacher_corpus) keeps TEACHER loaded -
# asking another model then gave HTTP 500 for both and the teacher rested 6 h while the director had nothing to do.
# The model already loaded is asked first.
# 8.11 (the Creator): the free remote Qwen3.8-27B (IteraCompute, until 24.11) first - no card, no router swap
# 7.12 (the Creator: "Treba do ucenia pridat dalsie lokalne modely. Hypotezy nech ma vzdy aspon 10."): three more
# local models on the router; the buffer still keeps HYP_BUFFER (10) hypotheses that may run now
HYP_TEACHERS = (("Groq-gpt-oss-120b", 60.0), ("Itera-Qwen3.8-27B", 300.0), ("Qwen3.6-35B-A3B", 1500.0), ("Qwen3.8-27B", 1500.0),
                ("Qwen3-14B", 900.0), ("Devstral-Small-2-24B", 1500.0), ("Qwen3.5-9B", 600.0), ("OxCoder-9B", 600.0))
NEXT_AUTHOR = {"core-structured": "programmed", "programmed": "teacher-deepseek", "teacher-deepseek": "core-structured"}
TEXT_EVERY = 3                    # without a generation: a text turn after every 3 drive turns   # text: a recipe on text, so the tolerance new abilities use up comes back (16.10)


def rotation_step(state: dict, world: World) -> str | None:
    """One turn of the rotation; None when the turn has nothing to do (the next turn is tried, then the generation)."""
    for _ in range(len(ROTATION)):
        k = state.get("rotation_i", 0) % len(ROTATION)
        state["rotation_i"] = k + 1
        turn = ROTATION[k]
        if turn == "logic":
            what = drive_step(state, world, only=lambda m: m.startswith(LOGIC))
        elif turn == "core":
            what = drive_step(state, world, author="core-structured")
        elif turn == "practice":
            what = drive_step(state, world, only=lambda m: not m.startswith(LOGIC))
        elif turn == "self":
            what = self_step(state, world)
        elif turn == "teacher":
            what = teacher_step(state, world)
        else:
            text_recipes = {k: v for k, v in all_recipes(state).items() if not k.startswith("drive:")}
            name = choose(state, recipes=text_recipes)
            what = None
            if name:
                attempt(state, world, name)
                what = f"attempt:{name}"
        if what:
            log_event({"event": "rotation", "turn": turn, "what": what})
            return f"rotation:{turn}:{what}"
    return None


SELF_GAP_H = 24.0      # the core's own tasks at most once per this many hours (the Creator 28.10: 25.-28.10 23 turns, none accepted)
# 6.11: its own practice now goes through packages with the checker's corrections (patches 168-170) - once per champion
# and at most every 6 h (the 24 h kept the cycle from the champions of a whole day)
SELF_GAP_H = 6.0


SELF_V = 4     # 7.11: the judge measures its writing now (2); its practice has no tasks without thinking in it (3, H-W1);
# 8.11: the whole replay + backward tasks + the writing pairs (4, H-W4)
# - a champion whose own practice was judged before gets one more
SELF_CHANGE = ("H-W4: the whole replay, its own and corrected tasks with as many prepared backward tasks, and the writing pairs "
               "(after H-W1: tasks without thinking in them are not practised)")
CHAIN_FLOOR = 0.75     # the Creator 7.11: if the chain falls below it, the core's own practice stops
CHAIN = ("skills/chain/new", "skills/chain/form")


def below_floor(row: dict | None, floor: float = CHAIN_FLOOR, alpha: float = 0.05) -> bool:
    """Is an ability certainly below the floor (one-sided exact binomial test)? One sample of 200 items swings: v54 itself
    has chain/form 0.725 on one and 0.80 on the other - a bare comparison would stop the practice on chance."""
    from math import comb

    c = (row or {}).get("correct") or ""
    n, k = len(c), c.count("1")
    if not n:
        return False
    p = sum(comb(n, i) * floor ** i * (1 - floor) ** (n - i) for i in range(k + 1))
    return p < alpha


def self_stop_reasons(rec: dict, board: dict | None) -> list[str]:
    """The Creator's conditions (7.11) for stopping the core's own practice after an attempt: the chain certainly below
    CHAIN_FLOOR, the chain or the writing significantly worse, or the text certainly worse. The champion stays (a
    refused challenger never replaces it) - the practice waits for the next decision."""
    from evo.engine import abilities

    why = []
    for k in CHAIN:
        if below_floor((board or {}).get(k)):
            why.append(f"{k} {(board or {})[k]['accuracy']:.3f} certainly below {CHAIN_FLOOR}")
    worse = (rec.get("abilities") or {}).get("worse") or []
    why += [f"{k} significantly worse" for k in worse if k in CHAIN or k == abilities.WRITING]
    return why


SELF_TEXT_DROP = 0.3      # the Creator 8.11: the text may cost up to this much; worse twice in a row stops the practice


def text_pause(state: dict, rec: dict) -> str | None:
    """The Creator 8.11: a cycle whose text is certainly worse by more than SELF_TEXT_DROP % once may be chance; twice
    in a row it is a systematic problem and the core's own practice stops (the chain and the writing stay strict)."""
    dec = (rec.get("verdict") or {}).get("decision") or {}
    gain = dec.get("gain_percent")
    drop = gain is not None and gain < -SELF_TEXT_DROP and dec.get("lo") is not None and dec["lo"] > 0
    state["self_text_drops"] = state.get("self_text_drops", 0) + 1 if drop else 0
    if state["self_text_drops"] >= 2:
        return f"text worse by more than {SELF_TEXT_DROP} % twice in a row ({gain} % now)"
    return None


def self_due(state: dict, name: str) -> bool:
    entry = state.get("self_tried", {}).get(name)
    if state.get("self_paused"):
        return False
    if entry is None:
        return True
    if entry.get("v", 1) >= SELF_V or entry.get("failed"):
        return False
    from evo.engine import abilities

    return abilities.WRITING in (abilities.board_of(name) or {})


def champion_new_to_self(state: dict) -> bool:
    if time.time() - state.get("self_last", 0) < SELF_GAP_H * 3600:
        return False
    return self_due(state, state["champion"]["name"])


def backward_tasks(n: int, seed: int = 0) -> list[str]:
    """n prepared chain tasks that need backward reasoning (modus tollens) - from the generator, seeds below the exam's,
    answered by construction (H-W4, 8.11)."""
    if n <= 0:
        return []
    from evo.learning import skills

    root = Path("data/self_v3/_backward") / f"s{seed % 1000}-{n}"
    p = skills.material("chain", n, root, start=700_000 + (seed * 9973) % 200_000, forms=(0,),
                        accept=lambda it, s: it.get("feat", {}).get("mode") == "backward")
    return [r for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


def balanced_answers(rows: list[str], seed: int = 0) -> list[str]:
    """6.11: the core's own chain tasks with every answer equally often (each capped at the rarest one). On v53 240 of
    its 337 kept tasks were "cannot tell" (the easiest to write): practising them through packages made chain/new
    WORSE (0.793 -> 0.727) while the same number of prepared tasks did not (0.813). Rows of other topics (the writing
    pairs) are kept as they are."""
    import random as _r

    groups: dict[str, list[str]] = {}
    other = []
    for r in rows:
        try:
            j = json.loads(r)
        except Exception:
            continue
        if j.get("topic") == "chain":
            groups.setdefault(str(j.get("text", "")).strip().lower(), []).append(r)
        else:
            other.append(r)
    if not groups:
        return other
    cap = min(len(g) for g in groups.values())
    rng = _r.Random(seed)
    out = list(other)
    for g in groups.values():
        rng.shuffle(g)
        out += g[:cap]
    rng.shuffle(out)
    return out


def self_step(state: dict, world: World) -> str | None:
    """The core's own practice (E1, the Creator 21.10: "the core must learn by itself"): on its diagnostic sample (items
    400-999, never the reserved 0-399) it sees what it got wrong and writes new tasks of that kind itself; an external
    checker keeps only well-formed, consistent tasks that are no copies, the answer is worked out by the solver, never
    taken from the core. Its own tasks + replay of every other skill (against forgetting) are the material; the judge
    decides as for every attempt. Once per champion; everything with its origin (author core-self, the help given)."""
    from evo.learning import drive

    champ = state["champion"]
    done = state.setdefault("self_tried", {})
    if not self_due(state, champ["name"]) or not hasattr(world, "selfwrite"):
        return None
    out = Path("data/self_v3") / f"{champ['name']}-{state.get('attempts', 0)}"
    state["self_last"] = time.time()
    try:
        summary = world.selfwrite(champ["checkpoint"], out, SELF_TASKS, SELF_TRIES)
    except Exception as exc:
        summary = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    if not summary or "kept" not in summary:          # the writing itself failed: not a try, it may come again
        log_event({"event": "selfwrite", "champion": champ["name"], "author": "core-self", "failed": True, **(summary or {})})
        fails = state.setdefault("self_fails", {})
        fails[champ["name"]] = fails.get(champ["name"], 0) + 1
        if fails[champ["name"]] >= 2:
            done[champ["name"]] = {"date": time.strftime("%Y-%m-%d %H:%M"), "failed": True}
        save_state(state)
        return None
    done[champ["name"]] = {"date": time.strftime("%Y-%m-%d %H:%M"), "v": SELF_V, **summary}
    log_event({"event": "selfwrite", "champion": champ["name"], "author": "core-self", **(summary or {})})
    own = out / "material.jsonl"
    corr = out / "corrections" / "material.jsonl"
    n_corr = int((summary or {}).get("corrected", 0))
    if not summary or summary.get("kept", 0) + n_corr < SELF_MIN or not own.exists():
        save_state(state)
        return None
    # 8.11 (H-W3/H-W4, the Creator: "začni"): the whole replay (27 500 rows - a cut of 2000-10 000 passed ~12 times
    # cost the chain), its own and corrected tasks with as many prepared backward (modus tollens) tasks - its own
    # tasks have almost none, and alone they took the "no" away (50 -> 23-31 of 77; with them 60/77) - and the writing
    # pairs (alone: writing 0.028 -> 0.058/0.064, nothing worse)
    replay = drive.build_material([], "package", seed=state.get("seed", 0))
    mix = out / "mix"
    mix.mkdir(parents=True, exist_ok=True)
    corr_rows = corr.read_text(encoding="utf-8").splitlines() if corr.exists() else []
    writing = [r for r in corr_rows if r.strip() and json.loads(r).get("topic") == "chain-writing"]
    tasks = balanced_answers(own.read_text(encoding="utf-8").splitlines()
                             + [r for r in corr_rows if r.strip() and json.loads(r).get("topic") != "chain-writing"],
                             state.get("seed", 0))
    back = backward_tasks(len(tasks), state.get("seed", 0))
    mine = tasks + back + writing
    rep = (replay / "material.jsonl").read_text(encoding="utf-8").splitlines()
    import random as _r
    rows = rep + mine
    _r.Random(state.get("seed", 0) + 1).shuffle(rows)
    (mix / "material.jsonl").write_text("\n".join(r for r in rows if r.strip()) + "\n", encoding="utf-8")
    s = drive.STRATEGIES["package"]
    name = "self:chain"
    # 6.11: trained through packages only (patch 168) - the whole-core practice on its own tasks cost the text in all
    # 6 tries since 29.10 (none accepted)
    recipe = {"steps": s["steps"], "trainer": "package", "package": int(s["package"]), "material": str(mix),
              "self": {"author": "core-self", "kept": summary.get("kept"), "corrected": n_corr, "own_share": summary.get("own_share")},
              "flags": {"--lr": s["lr"]}}
    before = state.get("_last_board")
    rec = attempt(state, world, name, recipes={name: recipe})
    board = state.get("_last_board") if state.get("_last_board") is not before else None
    from evo.engine import abilities as _ab

    champ_board = _ab.board_of(champ["name"]) or {}
    keys = list(CHAIN) + [_ab.WRITING]
    # what was changed and what it did (the Creator 7.11: "zapísať, čo zabralo, čo nie")
    log_event({"event": "self_result", "attempt": rec.get("attempt"), "champion": champ["name"], "change": SELF_CHANGE,
               "accepted": bool(rec.get("released")), "valid_yield": (summary or {}).get("valid_yield"),
               "trivial_refused": (summary or {}).get("trivial"),
               "text_gain": (((rec.get("verdict") or {}).get("decision")) or {}).get("gain_percent"),
               "before": {k: (champ_board.get(k) or {}).get("accuracy") for k in keys},
               "after": {k: ((board or {}).get(k) or {}).get("accuracy") for k in keys},
               "better": (rec.get("abilities") or {}).get("better"), "worse": (rec.get("abilities") or {}).get("worse")})
    stop = self_stop_reasons(rec, board)
    tp = text_pause(state, rec)
    if tp:
        stop.append(tp)
    try:                                     # the Creator 8.11: every cycle into lessons.json (what works, what not)
        from evo.engine import lessons as _lessons

        _lessons.write(DIR / "lessons.json", _lessons.load_rows(LOG))
    except Exception:
        pass
    if stop and not rec.get("released"):
        state["self_paused"] = {"date": time.strftime("%Y-%m-%d %H:%M"), "attempt": rec.get("attempt"), "why": stop,
                                "change": SELF_CHANGE}
        log_event({"event": "self_paused", "champion": champ["name"], "why": stop,
                   "note": "the core's own practice stops (the Creator 7.11); the champion stays - the next step is decided"})
    log_event({"event": "self", "attempt": rec.get("attempt"), "champion": champ["name"], "author": "core-self",
               "corrected": n_corr, "valid_yield": (summary or {}).get("valid_yield"),
               "help": "ukážky vlastných chýb z diagnostickej vzorky; odpovede počíta riešič; opravy odmietnutých návrhov "
                       "robí kontrolór (vonkajšia pomoc); replay ostatných schopností",
               "kept": summary.get("kept"), "own_share": summary.get("own_share"), "yield": summary.get("yield"),
               "accepted": bool(rec.get("released")), "abilities": rec.get("abilities")})
    return f"self:{name}"


def teacher_available(state: dict, world: World, what: str) -> bool:
    if what in ("teacher_tasks", "teacher_rank") and not DEEPSEEK_WEB:
        return False                                   # the web teacher is paused; nothing is asked of it
    return hasattr(world, what) and time.time() >= state.get("teacher_off_until", 0)


def teacher_failed(state: dict, what: str, error: str) -> None:
    """The site, the login or the browser failed: no teacher for TEACHER_PAUSE_H hours, the rest goes on without it."""
    state["teacher_off_until"] = time.time() + TEACHER_PAUSE_H * 3600
    log_event({"event": "teacher_error", "what": what, "error": error[:300], "pause_h": TEACHER_PAUSE_H})


# ------------------------------------------------------------------ never idle (the Creator 23.10)

def hyp_knobs(recipe: dict) -> dict | None:
    """A hypothesis recipe as the settings the teacher chose (to compare a new one with), or None."""
    try:
        f = recipe["flags"]
        return {"base": recipe.get("parent"), "lr": float(f["--lr"]), "steps": int(recipe["steps"]),
                "web": float(f.get("--bulk-frac", 0.9)), "code": float(f.get("--code-frac", 0.05)),
                "cause": recipe.get("cause") or recipe.get("why") or "", "cause_kind": recipe.get("cause_kind")}
    except (KeyError, TypeError, ValueError):
        return None


def hypothesis_avoid(state: dict, queue: list[dict] | None = None) -> list[dict]:
    """21.11 (the Creator): what a new hypothesis must differ from - the ones waiting in the buffer and the ones that
    failed on this champion (with the cause they stood on and how they ended: a refuted explanation)."""
    recipes, out = all_recipes(state), []
    worse = {h.get("recipe"): (h.get("abilities") or {}).get("worse") for h in state.get("history", [])
             if h.get("champion") == state["champion"]["name"]}
    for name, t in tried_on(state).items():
        if not str(name).startswith("hyp:") or t.get("outcome") == "accepted":
            continue
        k = hyp_knobs(recipes.get(name) or {})
        if k:
            g = t.get("gain")
            k["result"] = "failed" + (f": text {g:+.2f} %" if isinstance(g, (int, float)) else "") \
                + (f", worse {', '.join(worse[name])}" if worse.get(name) else "")
            out.append(k)
    for e in queue if queue is not None else hyp_buffer_load()["queue"]:
        k = hyp_knobs(e.get("recipe") or {})
        if k:
            out.append({**k, "result": "waiting in the queue"})
    return out[-30:]


def hypothesis_context(state: dict, queue: list[dict] | None = None) -> dict:
    """What the teacher is shown: the last attempts on this champion (recipe, text gain, abilities), its weak spots and
    the hypotheses a new one must differ from."""
    from evo.engine import abilities

    champ = state["champion"]["name"]
    rows = []
    for h in state.get("history", [])[-12:]:
        if h.get("champion", champ) != champ:
            continue
        rows.append({"recipe": h.get("recipe"), "gain": ((h.get("verdict") or {}).get("decision") or {}).get("gain_percent"),
                     "worse": (h.get("abilities") or {}).get("worse"), "better": (h.get("abilities") or {}).get("better"),
                     "note": h.get("note")})
    try:
        gaps = abilities.deficits(abilities.load(), champ)
    except Exception:
        gaps = []
    try:
        avoid = hypothesis_avoid(state, queue)
    except Exception:
        avoid = []
    try:
        metrics = sorted(abilities.board_of(champ) or {})
    except Exception:
        metrics = []
    return {"champion": champ, "attempts": rows, "deficits": first_never_right([g for g in gaps if "now" in g])[:8],
            "avoid": avoid, "metrics": metrics}


def first_never_right(gaps: list[dict]) -> list[dict]:
    """Abilities whose right answer the core never gives (e.g. "no" - modus tollens) come first: that is a rule it has
    not learned, not a little worse score - the most basic thing its own learning has to fix (audit 23.10)."""
    return sorted(gaps, key=lambda g: not g.get("never_right"))


def hypothesis_bases(state: dict) -> list[str]:
    """Recipes a hypothesis may build on: plain trainings (and averages of clones), not the drive's or the teachers'."""
    return [n for n, r in all_recipes(state).items() if "flags" in r and not r.get("collective") and not r.get("surgery")
            and not r.get("blend") and not n.startswith(("drive:", "self:", "teacher:", "hyp:", "blend:"))
            and not retired(state, n)]


def recipe_from_hypothesis(h: dict, recipes: dict) -> tuple[str, dict]:
    base = recipes[h["base"]]
    new = {**base, "flags": dict(base["flags"]), "steps": int(h["steps"]), "parent": h["base"].split("~")[0],
           "author": h.get("author"), "why": h.get("why"), "expect": h.get("expect"),
           **{k: h[k] for k in HYP_FIELDS if h.get(k)}}
    new["flags"]["--lr"] = f"{h['lr']:.1e}".replace("e-0", "e-")
    new["flags"]["--bulk-frac"] = f"{h['web']:.2f}"
    new["flags"]["--code-frac"] = f"{h['code']:.3f}".rstrip("0").rstrip(".")
    tag = f"lr{new['flags']['--lr']}-w{new['flags']['--bulk-frac']}-c{new['flags']['--code-frac']}-s{new['steps']}"
    return f"hyp:{new['parent']}~{tag}", new


# ------------------------------------------------------------------ the hypothesis buffer (the Creator 18.11)
# "pokiaľ nezíska hypotézu, nechcem aby čakal; nech žiada ďalšiu od iného učiteľa; aspoň 10 hypotéz do zoznamu, ktorý
# sa postupne obnovuje; uložia sa a postupne aplikujú" - the teachers are asked in turn (one that fails rests
# HYP_TEACHER_PAUSE_H), every usable answer goes into evo/director/hypotheses.json, the director takes them oldest
# first; one that was tried, became a recipe, belongs to a resting family or is older than HYP_MAX_AGE_H drops out.
HYP_BUFFER = 10
HYP_BUFFER_PATH = DIR / "hypotheses.json"
HYP_MAX_AGE_H = 72.0
HYP_TEACHER_PAUSE_H = 1.0          # the Creator 18.11 19:38: "6 hodín je veľa"
HYP_REMOTE = ("Groq-gpt-oss-120b", "Itera-Qwen3.8-27B")      # quick, off the card: asked after every step
HYP_BUFFER_ONLY = True                                      # the old one-teacher question is no longer asked
# 23.11: since 208 the answer is longer (cause, kind, refutation) - reasoning teachers (gpt-oss, Qwen3.8) spent the
# 2000 tokens thinking and the JSON was cut off after 94-530 characters (19 of Groq's 20 errors): 4096
HYP_MAX_TOKENS = 4096
HYP_PER_FAMILY = 3                 # 21.11: hypotheses of one base family waiting at once (14 of 20 were think-logic)
HYP_FIELDS = ("cause", "cause_kind", "change", "metric", "refute", "refuted_if", "quality", "mechanism")
HYP_KEEP_OLD = 5                   # patch 208: of the hypotheses without a checkable refutation, the most varied kept


def hyp_asks_one(world: World) -> bool:
    """The world can ask one named teacher (the buffer's way); a world without it keeps the old single question."""
    import inspect

    try:
        return "only" in inspect.signature(world.teacher_hypothesis).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def hyp_buffer_load(path: Path | None = None) -> dict:
    path = path or HYP_BUFFER_PATH
    try:
        b = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        b = {}
    b.setdefault("queue", [])
    b.setdefault("paused", {})
    return b


def hyp_buffer_save(b: dict, path: Path | None = None) -> None:
    path = path or HYP_BUFFER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def hyp_usable(state: dict, e: dict, recipes: dict, tried: dict, now: float) -> bool:
    """Worth keeping: not tried, not a recipe already, its base still there, not too old. 18.11 evening: a hypothesis
    whose family rests is kept too (it waits for its turn) - when every family rested, nobody was asked at all."""
    name = e.get("name")
    return bool(name) and name not in tried and name not in recipes \
        and e.get("recipe", {}).get("parent") in recipes and now - e.get("asked", now) < HYP_MAX_AGE_H * 3600


def mechanism_change(h: dict, avoid: list[dict]) -> dict:
    """Patch 208: against the last hypothesis of the same base family - did the kind of the cause change, or only the
    settings? (the first of its family: changed None). The settings as ratios and differences."""
    from evo.learning import teacher_deepseek as T

    prev = next((x for x in reversed(avoid) if T.family(x.get("base")) == T.family(h.get("base"))), None)
    if prev is None:
        return {"changed": None}
    out = {"changed": bool(h.get("cause_kind")) and h.get("cause_kind") != prev.get("cause_kind"),
           "vs": T.knobs_text(prev), "vs_kind": prev.get("cause_kind")}
    try:
        out.update({"lr_x": round(float(h["lr"]) / float(prev["lr"]), 3),
                    "steps_x": round(float(h["steps"]) / float(prev["steps"]), 3),
                    "web_d": round(float(h["web"]) - float(prev["web"]), 3),
                    "code_d": round(float(h["code"]) - float(prev["code"]), 3)})
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        pass
    return out


def hyp_prune_old(b: dict) -> list[dict]:
    """Patch 208 (the Creator 21.11), once: the hypotheses asked before the checkable refutation are thinned to the
    HYP_KEEP_OLD most varied ones - one of every base family first, then the farthest from those kept. The others are
    set aside as vyradena_pred_208 (kept in the buffer file, NOT counted as failures of a teacher or a problem)."""
    from evo.learning import teacher_deepseek as T

    old = [e for e in b["queue"] if not (e.get("recipe") or {}).get("refute")]
    keep, seen = [], set()
    for e in old:
        f = (e.get("recipe") or {}).get("parent")
        if f not in seen and len(keep) < HYP_KEEP_OLD:
            keep.append(e)
            seen.add(f)
    rest = [e for e in old if e not in keep]
    while len(keep) < HYP_KEEP_OLD and rest:
        far = lambda e: min(T.far_settings(hyp_knobs(e["recipe"]) or {}, hyp_knobs(k["recipe"]) or {}) for k in keep) if keep else 0
        e = max(rest, key=far)
        keep.append(e)
        rest.remove(e)
    out = [{**e, "status": "vyradena_pred_208", "retired": time.strftime("%Y-%m-%d %H:%M"),
            "note": "bez vyvracajúcej podmienky a bez mechanistického vysvetlenia - výsledok by nebol prenositeľný"}
           for e in rest]
    b["queue"] = [e for e in b["queue"] if e not in rest]
    b.setdefault("retired", []).extend(out)
    b["pruned_208"] = time.strftime("%Y-%m-%d %H:%M")
    log_event({"event": "hyp_retired", "kept": [e["name"] for e in keep], "retired": [e["name"] for e in out],
               "families_kept": len({(e.get("recipe") or {}).get("parent") for e in keep}),
               "note": "jednorazové vyradenie pred patchom 208, nie zlyhanie"})
    return out


def hyp_conclusion(recipe: dict, rec: dict) -> dict:
    """Patch 208: after the judge, did the event the hypothesis named as its refutation happen? On a refused attempt:
    it happened -> the explanation was wrong; it did not -> the explanation may hold, the training fell short."""
    r = recipe.get("refute")
    m = rec.get("ability_metrics") or {}
    accepted = bool(rec.get("released"))
    out = {k: recipe.get(k) for k in ("cause_kind", "quality", "author") if recipe.get(k) is not None}
    if recipe.get("mechanism"):
        out["mechanism"] = recipe["mechanism"]
    if not isinstance(r, dict):
        return {**out, "nastala_vyvracajuca": None, "zaver": "bez_podmienky"}
    if r.get("metric") not in m:
        return {**out, "nastala_vyvracajuca": None, "zaver": "neoverene"}       # the abilities were not measured
    before, after = m[r["metric"]]
    gain = round(after - before, 4)
    refuted = gain < float(r["min_gain"])
    out.update({"target": r["metric"], "target_gain": gain, "min_gain": r["min_gain"]})
    if r.get("guard") in m:
        gb, ga = m[r["guard"]]
        out.update({"guard": r["guard"], "guard_drop": round(gb - ga, 4), "guard_broken": gb - ga > float(r["max_drop"])})
    if accepted:
        zaver = "prijate_vysvetlenie_neplatne" if refuted else "potvrdene"
    else:
        zaver = "vysvetlenie_nespravne" if refuted else "realizacia_nedostatocna"
    return {**out, "nastala_vyvracajuca": refuted, "zaver": zaver}


def hyp_top_up(state: dict, world: World, max_asks: int = 2, teachers: tuple[str, ...] | None = None) -> int:
    """Ask the next teachers in turn until the buffer holds HYP_BUFFER usable hypotheses (at most max_asks questions
    now). Returns how many were added."""
    if not hasattr(world, "teacher_hypothesis") or not hyp_asks_one(world):
        return 0
    now = time.time()
    b = hyp_buffer_load()
    recipes, tried = all_recipes(state), tried_on(state)
    b["queue"] = [e for e in b["queue"] if hyp_usable(state, e, recipes, tried, now)]
    if not b.get("pruned_208"):
        hyp_prune_old(b)
    bases = hypothesis_bases(state)                       # resting ones too: the hypothesis waits in the buffer
    names = [t for t, _ in HYP_TEACHERS if teachers is None or t in teachers]
    added = asks = 0
    # 21.11: ten hypotheses of resting families sat in the buffer for days and nobody was asked again - the target counts
    # the ones that may run now; those that wait may be at most as many again
    ready = lambda: sum(1 for x in b["queue"] if not family_resting(state, x["name"], now))
    while bases and names and ready() < HYP_BUFFER and len(b["queue"]) < 2 * HYP_BUFFER and asks < max_asks:
        free = [t for t in names if b["paused"].get(t, 0) <= now]
        if not free:
            break
        i = state.get("hyp_teacher_i", 0)
        t = free[i % len(free)]
        state["hyp_teacher_i"] = i + 1
        asks += 1
        ctx = {}
        try:
            ctx = hypothesis_context(state, b["queue"])
            h = world.teacher_hypothesis(ctx, bases, only=t)
            if "quality" not in h and ctx.get("_scores"):
                h = {**h, "quality": ctx["_scores"][-1]["quality"]}
            h = {**h, "mechanism": mechanism_change(h, ctx.get("avoid") or [])}
            name, recipe = recipe_from_hypothesis(h, recipes)
        except Exception as exc:
            for sc in (ctx or {}).get("_scores", []):
                log_event({"event": "hyp_quality", "teacher": t, **sc})
            b["paused"][t] = now + HYP_TEACHER_PAUSE_H * 3600
            log_event({"event": "hyp_buffer_error", "teacher": t, "error": f"{type(exc).__name__}: {exc}"[:300],
                       "pause_h": HYP_TEACHER_PAUSE_H})
            continue
        for sc in ctx.get("_scores", []):
            log_event({"event": "hyp_quality", "teacher": t, **sc})
        e = {"name": name, "recipe": recipe, "author": h.get("author") or f"teacher-{t}", "teacher": t, "asked": now,
             "date": time.strftime("%Y-%m-%d %H:%M"), "champion": state["champion"]["name"]}
        if not hyp_usable(state, e, recipes, tried, now) or any(x["name"] == name for x in b["queue"]):
            log_event({"event": "hyp_buffer_refused", "teacher": t, "name": name, "why": "tried, resting or already queued"})
            continue
        # 21.11 (the Creator): a new hypothesis must differ clearly from the ones before it - checked here too (a world
        # that does not ask through teacher_deepseek), and at most HYP_PER_FAMILY of one base family wait at once
        from evo.learning import teacher_deepseek as T
        k = hyp_knobs(recipe) or {}
        close = T.too_close(k, ctx.get("avoid") or hypothesis_avoid(state, b["queue"]))
        same = sum(1 for x in b["queue"] if (x.get("recipe") or {}).get("parent") == recipe.get("parent"))
        if close or same >= HYP_PER_FAMILY:
            log_event({"event": "hyp_buffer_refused", "teacher": t, "name": name,
                       "why": f"only nudges {close}" if close else f"{same} of its family wait already"})
            continue
        b["queue"].append(e)
        added += 1
        log_event({"event": "hyp_buffered", "teacher": t, "name": name, "why": recipe.get("why"), "size": len(b["queue"]),
                   **{x: recipe[x] for x in HYP_FIELDS if recipe.get(x)},
                   "help": f"návrh učiteľa ({t}), nie jadra"})
    hyp_buffer_save(b)
    return added


def hyp_pop(state: dict) -> dict | None:
    """The oldest usable hypothesis of the buffer (taken out of it), or None."""
    now = time.time()
    b = hyp_buffer_load()
    recipes, tried = all_recipes(state), tried_on(state)
    b["queue"] = [e for e in b["queue"] if hyp_usable(state, e, recipes, tried, now)]
    i = next((k for k, x in enumerate(b["queue"]) if not family_resting(state, x["name"], now)), None)
    e = b["queue"].pop(i) if i is not None else None
    hyp_buffer_save(b)
    return e


def hypothesis_step(state: dict, world: World) -> str | None:
    """The director has no hypothesis left: it does not stop (the Creator 23.10 - "keď riaditeľ nemá hypotézu, nech sa
    pýta cez DeepSeek; nesmie sa zastavovať"). The DeepSeek teacher is shown the last attempts and the weak spots and
    proposes one new training (every knob kept inside the safe ranges); if the teacher cannot be had or proposes
    something already tried, the director turns one knob of a recipe itself (a variation never tried on this
    champion). The training is an ordinary attempt - the judge decides, nothing else changes. Recorded with its
    author, its reason and its expectation."""
    import random

    if not hasattr(world, "teacher_hypothesis"):
        return None                                       # a world without the teacher (tests of the old waiting)
    recipes, tried = all_recipes(state), tried_on(state)
    # the Creator 18.11: never wait for one teacher - a buffer of HYP_BUFFER hypotheses from the teachers in turn,
    # filled even while every family rests (they wait in it for their turn)
    try:
        hyp_top_up(state, world, max_asks=3)
    except Exception as exc:                              # the buffer must never break the cycle
        log_event({"event": "hyp_buffer_failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
    # 7.11: the teacher was offered resting families and proposed only them (weak-language twice) - refused, idle again
    bases = [b for b in hypothesis_bases(state) if not family_resting(state, b)]
    if not bases:
        return idle_step(state, world, "no recipe to build a hypothesis on")
    name = recipe = None
    author, error = "teacher-deepseek", None
    popped = hyp_pop(state) if hyp_asks_one(world) else None
    if popped:
        name, recipe = popped["name"], popped["recipe"]
        author = popped.get("author") or f"teacher-{popped.get('teacher')}"
    elif HYP_BUFFER_ONLY and hyp_asks_one(world):
        error = "the hypothesis buffer is empty (every teacher asked in turn)"
    elif teacher_available(state, world, "teacher_hypothesis"):
        try:
            h = world.teacher_hypothesis(hypothesis_context(state), bases)
            name, recipe = recipe_from_hypothesis(h, recipes)
            author = h.get("author") or author
            if name in tried or name in recipes:
                error, name = f"the teacher proposed what was tried already: {name}", None
            elif family_resting(state, name):
                error, name = f"the teacher proposed a resting family: {name}", None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            teacher_failed(state, "hypothesis", error)
    else:
        error = "the teacher is resting after a failure"
    if name is None:
        author = "director-own"
        rng = random.Random(state["seed"] * 977 + state["attempts"])
        for _ in range(120):
            b = rng.choice(bases)
            m = mutate_recipe(b, recipes[b], rng)
            if m:
                cand = f"hyp:{m[0]}"
                if cand not in tried and cand not in recipes and not family_resting(state, cand):
                    name, recipe = cand, {**m[1], "author": author, "why": "a knob of a known recipe the champion never had"}
                    break
    if name is None:
        log_event({"event": "hypothesis_none", "champion": state["champion"]["name"], "error": error})
        return idle_step(state, world, error)
    state.setdefault("own_recipes", {})[name] = recipe
    log_event({"event": "hypothesis", "champion": state["champion"]["name"], "author": author, "name": name,
               "why": recipe.get("why"), "expect": recipe.get("expect"), "teacher_error": error,
               **{x: recipe[x] for x in HYP_FIELDS if recipe.get(x)},
               "help": f"návrh učiteľa ({author[8:]}), nie jadra" if author.startswith("teacher-") else None})
    state["phase"] = "testing a new hypothesis"
    rec = attempt(state, world, name)
    try:
        hyp = (rec or {}).get("hypothesis") or {}
        log_event({"event": "hyp_outcome", "champion": state["champion"]["name"], "name": name, "author": author,
                   "accepted": bool((rec or {}).get("released")),
                   "gain_percent": (((rec or {}).get("verdict") or {}).get("decision") or {}).get("gain_percent"),
                   **hyp})
    except Exception as exc:
        log_event({"event": "hyp_outcome_failed", "name": name, "error": f"{type(exc).__name__}: {exc}"[:200]})
    save_state(state)
    return f"hypothesis:{author}:{name}"


FRESH_TRIES = 3          # practices of one target on one champion before the core turns to another
# one factor changed per round (steps, then the learning rate); after the last round the core's own practice is spent
FRESH_ROUNDS = ((4000, "1e-4"), (8000, "1e-4"), (16000, "1e-4"), (8000, "5e-5"), (4000, "2e-4"))


def fresh_think_step(state: dict, world: World, why: str | None = None) -> str | None:
    """The Creator 18.11 ("nemôže tam vznikať výpadok učenia; samotné jadro má rozmýšľať o vylepšení a stále hľadať
    riešenia"): when every recipe, hypothesis, blend and drive rests, the core does not wait - it takes its own weakest
    ability after thinking (its board) and practises it on NEW tasks with the way written in its thinking (a seed of
    its own every time, never the judge's items) + the replay. An ordinary attempt: the judge decides, the champion
    stays unless it passes. A self: practice, so it does not rest like the recipes."""
    from evo.engine import abilities as A
    from evo.learning import drive, thinking

    board = A.board_of(state["champion"]["name"]) or {}
    cand = sorted((board[m]["accuracy"], m) for m in A.THINK_METRICS if m in board and board[m].get("accuracy") is not None)
    if not cand:
        return None
    # 19.11: 27 practices of conflict/think in a row on v58, none passed - the same way again and again. A target that
    # failed FRESH_TRIES times on this champion gives way to the next weakest; when every target failed, a new round
    # starts with twice the steps (a different factor, not the same try once more)
    champ = state["champion"]["name"]
    fails = {m: sum(1 for h in state.get("history", []) if h.get("champion") == champ and not h.get("released")
                    and str(h.get("recipe", "")).startswith(f"self:think-{'-'.join(m.split('/')[1:])}-")) for _, m in cand}
    rnd = min(fails.values()) // FRESH_TRIES
    if rnd >= len(FRESH_ROUNDS):
        # 21.11: after the third round (16 000 steps) it went on at 16 000 steps, round after round - the same way
        # again. Every way of its own is spent on this champion: the step gives way (hypotheses, the next champion)
        if not state.get("fresh_think_spent") == champ:
            state["fresh_think_spent"] = champ
            log_event({"event": "self_think_spent", "champion": champ, "rounds": len(FRESH_ROUNDS),
                       "note": "every target failed in every round on this champion - the core waits for a new one"})
        return None
    acc, target = next(((a, m) for a, m in cand if fails[m] < (rnd + 1) * FRESH_TRIES), cand[0])
    steps, lr = FRESH_ROUNDS[rnd]
    n = state.get("fresh_think_n", 0) + 1
    state["fresh_think_n"] = n
    seed = state.get("seed", 0) * 1000 + n
    replay = drive.build_material([], "package", seed=seed)
    out = Path("data/drive_v1/self-think")
    out.mkdir(parents=True, exist_ok=True)
    # 19.11 afternoon: practising chains made chain-think better (0.69 -> 0.95+) but deduction/think worse in 3 of 3 -
    # the package trainer reads its material only, without the common thinking replay - so it goes in here
    rows = ((replay / "material.jsonl").read_text(encoding="utf-8").splitlines() + thinking.fresh_rows(target, seed)
            + thinking.replay_rows(1000, seed=seed)
            + (thinking.rows("deduction", DED_EXTRA, seed + 17) if target != A.THINK_DED else []))
    import random as _r
    _r.Random(seed).shuffle(rows)
    (out / "material.jsonl").write_text("\n".join(r for r in rows if r.strip()) + "\n", encoding="utf-8")
    name = f"self:think-{'-'.join(target.split('/')[1:])}-{n}"
    recipe = {"steps": steps, "trainer": "package", "package": 16, "material": str(out), "flags": {"--lr": lr},
              "self": {"author": "core-self", "target": target, "now": acc, "seed": seed, "round": rnd,
                       "failed_here": fails[target]}}
    log_event({"event": "self_think", "champion": state["champion"]["name"], "author": "core-self", "name": name,
               "target": target, "now": acc, "why": why,
               "cause": f"moja najslabšia schopnosť po premýšľaní, ktorú som tu ešte nevyčerpala, je {target} ({acc:.2f}); "
                        f"precvičím ju na nových úlohách ({steps} krokov, lr {lr})",
               "help": "postup v premýšľaní vypísal riešič (vonkajšia pomoc); výber schopnosti je jadra"})
    state["phase"] = "the core practises its weakest ability (nothing else left)"
    attempt(state, world, name, recipes={name: recipe})
    save_state(state)
    return name


# ------------------------------------------------------------------ patch 209: the contradiction, shallow -> deep
# The Creator 21.11 (his design, adjusted): the curriculum practises depth 0, then 1, 2, 3 - a level is passed when the
# CHAMPION reaches CURR_PASS on the gate (abilities.gate_items, never the judge's items) with the lower 95 % bound at
# least CURR_FLOOR; CURR_OTHERS of the other depths stay in the material (212); if the level before falls under CURR_FLOOR the
# curriculum steps back. Measured 21.11: the full way of a depth-3 item is 92 tokens, the judge lets the core think 80 -
# so the curriculum writes the SHORT way at every level. A deep-only control (the same way, steps and champion) runs
# right after the first curriculum attempt of a level (one card: not at the same time). The escape valve: CURR_MAX
# attempts or CURR_DAYS on a level - if depth 1 rose (McNemar on the same gate items) the next level, else mechanism B
# (fresh items like the champion's own gate errors) for CURR_B more; then the problem is parked.
CURR_EVERY = 3            # at most every 3rd attempt is the curriculum's
CURR_PASS, CURR_FLOOR = 0.85, 0.80
CURR_OTHERS = 0.4        # patch 212: the share of the other depths in every level (was 30 % of the level before only)
CURR_MAX, CURR_DAYS, CURR_B = 15, 7.0, 10
CURR_STEPS, CURR_LR, CURR_ROWS = 4000, "1e-4", 6000
# patch 210 (the Creator 21.11): the short way must not hurt the shallow - after PILOT_N curriculum attempts on levels
# 0-1, depth 0 and 1 of their challengers against the champion (the judge's items, pooled, McNemar one-sided p <
# PILOT_P): worse -> the full way on depth 0-1 (it fits the cap there), the short on 2-3. And once, after CAP_DIAG_AFTER
# curriculum attempts, the gate with a thinking budget of CAP_DIAG tokens - a diagnostic outside the judge
PILOT_N, PILOT_P = 2, 0.05
# patch 211 (the Creator 21.11): a third state - p between PILOT_P and PILOT_UNSURE is not enough evidence either way:
# the short way stays and the pilot waits for PILOT_N more attempts (at most PILOT_MAX in all), then decides at PILOT_P
PILOT_UNSURE, PILOT_MAX = 0.20, 6
CAP_DIAG, CAP_DIAG_AFTER = 128, 4


def curriculum_state(state: dict) -> dict:
    return state.setdefault("curriculum", {"level": 0, "mechanism": "A", "at_level": 0, "since": time.time(),
                                           "deep_share": 0.0, "gates": {}, "budget": CURR_MAX, "pairs": []})


def gate_of(state: dict, world: World) -> dict | None:
    """The gate report of the current champion (measured once per champion)."""
    from evo.engine import abilities as A

    c = curriculum_state(state)
    champ = state["champion"]
    if champ["name"] not in c["gates"]:
        e = world.gate(champ["checkpoint"]) if hasattr(world, "gate") else None
        r = A.gate_report(e) if e else None
        if r is None:
            return None
        c["gates"] = {**{k: v for k, v in list(c["gates"].items())[-5:]}, champ["name"]: r}
        log_event({"event": "curriculum_gate", "champion": champ["name"],
                   "by_depth": {d: {k: v.get(k) for k in ("n", "right", "accuracy", "low", "final", "medzikroky_uspesnost",
                                                          "medzikroky_ciastocne", "medzikroky_zaciatok")}
                                for d, v in r.items()}})
    return c["gates"][champ["name"]]


def _passed(g: dict, level: int) -> bool:
    x = g.get(level) or g.get(str(level))
    return bool(x) and x["accuracy"] >= CURR_PASS and x["low"] >= CURR_FLOOR


def _lvl(g: dict, level: int) -> dict:
    return g.get(level) or g.get(str(level)) or {}


def curriculum_level(state: dict, g: dict) -> int:
    """Move the level by the champion's gate: up while passed, one back if the level before fell under the floor."""
    c = curriculum_state(state)
    old = c["level"]
    while c["level"] < 3 and _passed(g, c["level"]):
        c["level"] += 1
    if c["level"] == old and old > 0 and _lvl(g, old - 1).get("accuracy", 1.0) < CURR_FLOOR:
        c["level"] = old - 1
    if c["level"] != old:
        c.update({"at_level": 0, "since": time.time(), "budget": CURR_MAX, "mechanism": "A",
                  "level_gate": {d: _lvl(g, d).get("part") for d in range(4)}})
        log_event({"event": "curriculum_level", "from": old, "to": c["level"], "champion": state["champion"]["name"],
                   "gate": {d: _lvl(g, d).get("accuracy") for d in range(4)}})
    c.setdefault("level_gate", {d: _lvl(g, d).get("part") for d in range(4)})
    return c["level"]


def escape_valve(state: dict, g: dict) -> str | None:
    """CURR_MAX attempts (or CURR_DAYS) on one level without passing it: depth 1 (the next one) against the gate
    when the level began - risen significantly: go on deeper anyway; else another mechanism, or park the problem."""
    from evo.learning.skills import mcnemar

    c = curriculum_state(state)
    if c["at_level"] < c["budget"] and time.time() - c["since"] < CURR_DAYS * 86400:
        return None
    nxt = min(3, c["level"] + 1)
    then, now = (c.get("level_gate") or {}).get(nxt) or (c.get("level_gate") or {}).get(str(nxt)), _lvl(g, nxt).get("part")
    t = mcnemar(then, now) if then and now and len(then) == len(now) else None
    rose = bool(t) and t["only_b"] > t["only_a"] and t["p"] < 0.05
    numbers = {"level": c["level"], "attempts": c["at_level"], "mechanism": c["mechanism"],
               "gate_now": {d: _lvl(g, d).get("accuracy") for d in range(4)}, "next_test": t}
    if rose and c["level"] < 3:
        what = "deeper"
        c.update({"level": nxt, "at_level": 0, "since": time.time(), "budget": CURR_MAX, "mechanism": "A",
                  "level_gate": {d: _lvl(g, d).get("part") for d in range(4)}})
    elif c["mechanism"] == "A":
        what = "mechanism_B"
        c.update({"mechanism": "B", "at_level": 0, "since": time.time(), "budget": CURR_B})
    else:
        what = "parked"
        c["parked"] = state["champion"]["name"]
    log_event({"event": "escape_valve", "decision": what, **numbers})
    try:
        from evo.engine import problems as P

        reg = P.load()
        p = reg.setdefault("problems", {}).setdefault(THINK_CONFLICT, {"metric": THINK_CONFLICT})
        p.setdefault("escape_valve", []).append({"date": time.strftime("%Y-%m-%d %H:%M"), "decision": what, **numbers})
        P.save(reg)
    except Exception as exc:
        log_event({"event": "escape_valve_register_failed", "error": f"{type(exc).__name__}: {exc}"[:200]})
    return what


THINK_CONFLICT = "skills/conflict/think"


def curriculum_due(state: dict) -> bool:
    c = curriculum_state(state)
    # patch 215 (the Creator 23.11 "spusti"): one diagnostic attempt at once - after the 212 material ran its course
    # (at least 5 attempts on the level with it: 22./23.11 there were 10)
    if not c.get("diag_215") and c.get("mix_212") and c.get("at_level", 0) >= 5:
        c["diag_215"] = "pending"
    if c.get("diag_215") == "pending":
        return True
    resume_220(state)
    compact_222(state)
    way_by_level_223(state)
    if c.get("paused"):
        return False
    if c.get("parked") == state["champion"]["name"]:
        return False
    if c.get("pending_control"):
        return True
    return state.get("attempts", 0) - c.get("last_attempt", -CURR_EVERY) >= CURR_EVERY


FOUNDATION = True          # patch 219 (the Creator 23.11): binding, negation, transfer - reported beside the judge
SHADOW_DRIFT = True        # patch 218 (the Creator 23.11): the median + replicate shadow of the slow-forgetting rule

# 23.11 (the Creator "môžeš hneď"): deduction/think was worse in 17 of 18 curriculum attempts and 19 of 45 self
# practices on v61 (mean -0.006, the slow-forgetting rule counts it) - 6000 rows of contradiction against 1000 of
# deduction in the replay. DED_EXTRA more deduction rows (one step and short chains, never the judge's): 2000 in all -
# a first step (the Creator 23.11: 3000 would thin the contradiction by 20 %; 2000 by 10 %, raised only if not enough)
DED_EXTRA = 1000


def curriculum_material(state: dict, rows: list[str], seed: int, more_deduction: bool = True, conflict_replay: bool = True) -> str:
    from evo.learning import drive, thinking

    replay = drive.build_material([], "package", seed=seed)
    out = Path("data/drive_v1/curriculum")
    out.mkdir(parents=True, exist_ok=True)
    rows = ((replay / "material.jsonl").read_text(encoding="utf-8").splitlines() + rows
            + thinking.replay_rows(1000, seed=seed, **({} if conflict_replay else {"conflict": False}))
            + (thinking.rows("deduction", DED_EXTRA, seed + 17) if more_deduction else []))
    import random as _r
    _r.Random(seed).shuffle(rows)
    (out / "material.jsonl").write_text("\n".join(r for r in rows if r.strip()) + "\n", encoding="utf-8")
    return str(out)


def mix_212(state: dict) -> bool:
    """Patch 212, once: the material changed (no pure level) - the pilot's decision (the full way on depth 0-1) rested on
    a mistaken cause (depth 1 fell as much with the full way, attempts 4-6) and is undone; the pilot and the level's
    escape counters start again under the new material."""
    c = curriculum_state(state)
    if c.get("mix_212"):
        return False
    undone = {k: c.pop(k) for k in ("way_by_depth", "pilot", "pilot_done", "pilot_wait") if k in c}
    c.update({"mix_212": time.strftime("%Y-%m-%d %H:%M"), "at_level": 0, "since": time.time(), "budget": CURR_MAX,
              "mechanism": "A"})
    log_event({"event": "curriculum_mix_212", "undone": {k: v for k, v in undone.items() if k != "pilot"},
               "note": "čistá úroveň 0 zhoršila hĺbku 1 v 6 zo 6 pokusov aj s plným postupom - príčina je zloženie, "
                       "nie krátky postup; odteraz 60 % úrovne a 40 % ostatných hĺbok, pilot znova"})
    return True


def resume_220(state: dict) -> bool:
    """Patch 220 (the Creator 23.11 "1"): diag 215 showed the short way of the deep rows was the culprit (depth 0
    0.721 -> 0.784 with the full way, p 0.016) - the curriculum resumes, once, with the FULL way at every depth and the
    212 mix + the 217 deduction replay. The pilot is closed (it chose the way from a mistaken cause twice); the level's
    escape counters start again under the new material."""
    c = curriculum_state(state)
    if c.get("resume_220") or not c.get("paused") or c.get("diag_215") != "hlbka0_drzi_vinnik_je_kratky_postup":
        return False
    was = c.pop("paused")
    for k in ("pilot", "pilot_wait"):
        c.pop(k, None)
    c.update({"resume_220": time.strftime("%Y-%m-%d %H:%M"), "way_by_depth": {k: "full" for k in range(4)},
              "pilot_done": True, "at_level": 0, "since": time.time(), "budget": CURR_MAX, "mechanism": "A"})
    log_event({"event": "curriculum_resume_220", "was": was, "way_by_depth": "plný na všetkých hĺbkach",
               "note": "rozhodnutie Tvorcu 23.11 po diagnostike 215 - kurikulum pokračuje s plným postupom"})
    return True


def compact_222(state: dict) -> bool:
    """Patch 222 (the Creator 24.11 "áno"), once: depth 2-3 written the compact way (the full way without the rule
    repeated) - the full way there is 86 / 115 tokens against the judge's cap of 80 and was cut 20-36 % of the time.
    Depth 0-1 stay full (one change)."""
    c = curriculum_state(state)
    if c.get("compact_222") or not c.get("resume_220"):
        return False
    c.update({"compact_222": time.strftime("%Y-%m-%d %H:%M"), "way_by_depth": {0: "full", 1: "full", 2: "compact", 3: "compact"}})
    log_event({"event": "curriculum_compact_222", "way_by_depth": "plný na hĺbke 0-1, kompaktný na 2-3",
               "note": "plný postup hĺbky 2-3 mal 86/115 tokenov pri strope 80 (useknuté 20-36 %)"})
    return True


FULL_WAY = {k: "full" for k in range(4)}
COMPACT_DEEP = {0: "full", 1: "full", 2: "compact", 3: "compact"}


def way_by_level_223(state: dict) -> bool:
    """Patch 223 (the Creator 25.11 "ok môžeš"), once: the way follows the level being practised. 5 attempts with the
    compact deep rows (A-23..27): depth 0 69-76 of 111 every time (v61 80, the full way 84-88), depth 2 63-67 and
    depth 3 57-64 (v61 61 / 57). Levels 0-1 aim at the shallow depths - the full way everywhere (best there; a deep row
    cut by the cap at the exam matters little at these levels); levels 2-3 aim at the deep ones - the compact way
    there (fits the cap)."""
    c = curriculum_state(state)
    if c.get("way_223") or not c.get("compact_222"):
        return False
    c.update({"way_223": time.strftime("%Y-%m-%d %H:%M"),
              "way_by_level": {0: FULL_WAY, 1: FULL_WAY, 2: COMPACT_DEEP, 3: COMPACT_DEEP}})
    log_event({"event": "curriculum_way_223", "way_by_level": "úroveň 0-1 plný všade, úroveň 2-3 kompaktný na hĺbke 2-3",
               "note": "kompaktný postup: hĺbka 0 69-76/111 v 5 z 5 pokusov (plný 84-88), hĺbka 2-3 +2 až +6"})
    return True


def level_way(c: dict, level: int):
    """The way of the rows of one level: by the level (223) when set, else the one way of all levels."""
    by = c.get("way_by_level") or {}
    return by.get(level) or by.get(str(level)) or c.get("way_by_depth") or "short"


def curriculum_step(state: dict, world: World) -> str | None:
    """One attempt of the curriculum (or its pending deep-only control). An ordinary attempt: the judge decides."""
    from evo.engine import abilities as A
    from evo.learning import thinking

    if not hasattr(world, "gate") or not curriculum_due(state):
        return None
    c = curriculum_state(state)
    champ = state["champion"]["name"]
    if c.get("diag_215") == "pending":
        return fullway_diagnostic(state, world)
    pend = c.get("pending_control")
    if pend:
        c.pop("pending_control")
        if pend["champion"] != champ:            # another champion now: the pair would compare different starts
            log_event({"event": "curriculum_pair_invalid", "pair": pend, "champion": champ})
            return None
        seed = pend["seed"]
        name = f"self:curr-control-L{pend['level']}-{pend['n']}"
        recipe = {"steps": pend["steps"], "trainer": "package", "package": 16, "flags": {"--lr": CURR_LR},
                  "material": curriculum_material(state, thinking.control_rows(CURR_ROWS, seed), seed),
                  "diagnostic": True, "self": {"author": "core-self", "target": THINK_CONFLICT, "control_of": pend["name"]}}
        log_event({"event": "curriculum_control", "name": name, "pair": pend["name"], "champion": champ,
                   "started": time.time(), "pair_started": pend["started"]})
        rec = attempt(state, world, name, recipes={name: recipe})
        curriculum_compare(state, pend, rec)
        save_state(state)
        return name
    mix_212(state)
    g = gate_of(state, world)
    if g is None:
        return None
    level = curriculum_level(state, g)
    if escape_valve(state, g) == "parked":
        save_state(state)
        return None
    level = c["level"]
    n = c.get("n", 0) + 1
    c.update({"n": n, "last_attempt": state.get("attempts", 0)})
    seed = state.get("seed", 0) * 1000 + 500 + n
    like = None
    if c["mechanism"] == "B":                    # the core's own gate errors: fresh items with their features
        items = A.gate_items()
        part = _lvl(g, level).get("part") or ""
        mine = [it for it in items if it["feat"]["depth"] == level]
        like = [{**it["feat"], "lang": it["lang"]} for it, ok in zip(mine, part) if ok == "0"] or None
    rows = thinking.curriculum_rows(level, CURR_ROWS, seed, level_way(c, level), CURR_OTHERS,
                                    c.get("deep_share", 0.0), like)
    name = f"self:curr-conflict-L{level}-{c['mechanism']}-{n}"
    recipe = {"steps": CURR_STEPS, "trainer": "package", "package": 16, "flags": {"--lr": CURR_LR},
              "material": curriculum_material(state, rows, seed),
              "self": {"author": "core-self", "target": THINK_CONFLICT, "level": level, "mechanism": c["mechanism"]}}
    prev = _lvl(g, level - 1) if level else {}
    log_event({"event": "curriculum", "champion": champ, "name": name, "uroven": level,
               "podiel_ostatnych": CURR_OTHERS, "uspesnost_predchadzajucej": prev.get("accuracy"),
               "uspesnost_dalsej": _lvl(g, min(3, level + 1)).get("accuracy"),
               "uspesnost_aktualnej": _lvl(g, level).get("accuracy"), "mechanism": c["mechanism"],
               "deep_share": c.get("deep_share", 0.0), "attempt_at_level": c["at_level"] + 1,
               "cause": f"protirečenie na hĺbke {level} ({_lvl(g, level).get('accuracy')}) je pod {CURR_PASS}; "
                        + "precvičím túto úroveň; postup po hĺbkach: "
                        + json.dumps(level_way(c, level), ensure_ascii=False),
               "help": "postup v premýšľaní vypísal riešič (vonkajšia pomoc); poradie úrovní je návrh Tvorcu"})
    c["at_level"] += 1
    first = not any(p.get("level") == level for p in c.get("pairs", []))
    started = time.time()
    rec = attempt(state, world, name, recipes={name: recipe})
    after = (((rec or {}).get("conflict_depth") or {}).get("after") or {})
    if after:                                   # patch 213: the steps of every attempt, not only the final answers
        log_event({"event": "curriculum_steps", "name": name, "uroven": level,
                   **{k: after.get(k) for k in ("uspesnost_finalna", "uspesnost_medzikrokov", "uspesnost_kombinovana",
                                                 "medzikroky_uspesnost", "medzikroky_ciastocne", "medzikroky_zaciatok",
                                                 "medzikroky_po_hlbkach", "useknutie_po_hlbkach")},
                   "champion_before": {k: ((rec.get("conflict_depth") or {}).get(k)) for k in
                                       ("uspesnost_finalna", "medzikroky_uspesnost", "medzikroky_ciastocne",
                                        "medzikroky_zaciatok")}})
        cut = cut_warning(after.get("useknutie_po_hlbkach"))
        if cut:
            log_event({"event": "curriculum_cut_warning", "name": name, **cut})
    try:
        pilot_check(state, rec, level)
        cap_diagnostic(state, world)
    except Exception as exc:
        log_event({"event": "curriculum_check_failed", "error": f"{type(exc).__name__}: {exc}"[:200]})
    if first:
        c["pending_control"] = {"name": name, "champion": champ, "level": level, "steps": CURR_STEPS, "seed": seed,
                                "n": n, "started": started, "depth": (rec or {}).get("conflict_depth")}
    save_state(state)
    return name


CUT_WARN = 0.20      # patch 221: above this share of thinking stopped by the cap a depth's score says little


def cut_warning(by_depth: dict | None) -> dict | None:
    """Patch 221: the depths where the cap stopped more than CUT_WARN of the thinking - their answers may measure the
    cap rather than the core. A warning in the log; the judge and its cap are unchanged."""
    hit = {int(k): v for k, v in (by_depth or {}).items() if v is not None and v > CUT_WARN}
    if not hit:
        return None
    return {"hlbky": hit, "hranica": CUT_WARN,
            "note": "premýšľanie useknuté stropom častejšie ako hranica - výsledok týchto hĺbok môže merať strop, nie jadro"}


def _one_sided_worse(before: str, after: str) -> dict | None:
    """McNemar, one-sided: did `after` lose significantly more items than it won?"""
    from evo.learning.skills import mcnemar

    if not before or not after or len(before) != len(after):
        return None
    t = mcnemar(before, after)
    p = t["p"] / 2 if t["only_a"] > t["only_b"] else 1.0
    return {**t, "p_worse": round(p, 5), "delta": round((after.count("1") - before.count("1")) / len(before), 4)}


def pilot_check(state: dict, rec: dict | None, level: int) -> str | None:
    """Patch 210: after PILOT_N curriculum attempts on level 0-1, did the short way hurt depth 0 or 1?"""
    c = curriculum_state(state)
    if c.get("pilot_done") or level > 1:
        return None
    dep = (rec or {}).get("conflict_depth") or {}
    before, after = dep.get("parts") or {}, (dep.get("after") or {}).get("parts") or {}
    if not before or not after:
        return None
    c.setdefault("pilot", []).append({k: [before.get(k) or before.get(str(k)), after.get(k) or after.get(str(k))] for k in (0, 1)})
    if len(c["pilot"]) < max(PILOT_N, c.get("pilot_wait", 0)):
        return None
    tests = {k: _one_sided_worse("".join(x[k][0] or "" for x in c["pilot"]), "".join(x[k][1] or "" for x in c["pilot"]))
             for k in (0, 1)}
    hurt = [k for k, t in tests.items() if t and t["p_worse"] < PILOT_P]
    unsure = [k for k, t in tests.items() if t and PILOT_P <= t["p_worse"] < PILOT_UNSURE]
    if not hurt and unsure and len(c["pilot"]) + PILOT_N <= PILOT_MAX:
        c["pilot_wait"] = len(c["pilot"]) + PILOT_N
        log_event({"event": "curriculum_pilot", "tests": tests, "hurt": [], "unsure": unsure, "attempts": len(c["pilot"]),
                   "decision": f"nedostatočný dôkaz - krátky postup ostáva, čakám na {PILOT_N} ďalšie pokusy"})
        return "insufficient_evidence"
    c["pilot_done"] = True
    if hurt:
        c["way_by_depth"] = {0: "full", 1: "full", 2: "short", 3: "short"}
    log_event({"event": "curriculum_pilot", "tests": tests, "hurt": hurt,
               "decision": "plný postup na hĺbke 0-1, krátky na 2-3" if hurt else "krátky postup na všetkých hĺbkach"})
    return "full_on_shallow" if hurt else "short_everywhere"


def cap_diagnostic(state: dict, world: World) -> dict | None:
    """Patch 210, once: the champion's gate with CAP_DIAG thinking tokens against the judge's cap - outside the judge."""
    from evo.engine import abilities as A

    c = curriculum_state(state)
    if c.get("cap_diag") or c.get("n", 0) < CAP_DIAG_AFTER or not hasattr(world, "gate"):
        return None
    champ = state["champion"]
    g80 = c["gates"].get(champ["name"]) or {}
    e = world.gate(champ["checkpoint"], cap=CAP_DIAG)
    g = A.gate_report(e) if e else None
    if not g:
        return None
    out = {"champion": champ["name"], "cap": CAP_DIAG, "date": time.strftime("%Y-%m-%d %H:%M"),
           "by_depth": {d: {"cap80": _lvl(g80, d).get("accuracy"), f"cap{CAP_DIAG}": _lvl(g, d).get("accuracy"),
                            "final80": _lvl(g80, d).get("final"), f"final{CAP_DIAG}": _lvl(g, d).get("final")}
                        for d in range(4)},
           "note": "diagnostika mimo sudcu: či by dlhšie premýšľanie pomohlo; nerozhoduje o ničom"}
    c["cap_diag"] = out
    log_event({"event": "curriculum_cap_diagnostic", **out})
    return out


def fullway_diagnostic(state: dict, world: World) -> str:
    """Patch 215 (the Creator 23.11): ONE attempt, one change - the mixed material of 212 with the FULL way at every
    depth. Depth 0 fell to ~0.40 in 10 of 10 attempts wherever deep rows were written the short way (212, the control),
    and rose with a pure level 0. Depth 0 holds -> the short way's form is the culprit; it falls anyway -> deep rows push
    the direct ones out whatever their form. Not a curriculum attempt (no level count); the curriculum pauses after it
    until the Creator decides."""
    from evo.learning import thinking
    from evo.learning.skills import mcnemar

    c = curriculum_state(state)
    n = c.get("n", 0) + 1
    seed = state.get("seed", 0) * 1000 + 500 + n
    c.update({"n": n, "last_attempt": state.get("attempts", 0)})
    rows = thinking.curriculum_rows(0, CURR_ROWS, seed, {k: "full" for k in range(4)}, CURR_OTHERS, 0.0)
    name = f"self:curr-diag-fullway-{n}"
    recipe = {"steps": CURR_STEPS, "trainer": "package", "package": 16, "flags": {"--lr": CURR_LR},
              "material": curriculum_material(state, rows, seed, more_deduction=False), "diagnostic": True,
              "self": {"author": "core-self", "target": THINK_CONFLICT, "level": 0, "diagnostic": "full way everywhere"}}
    log_event({"event": "curriculum_diag_215", "phase": "start", "name": name, "champion": state["champion"]["name"],
               "note": "zmiešaný materiál 212, plný postup na všetkých hĺbkach - jediná zmena"})
    rec = attempt(state, world, name, recipes={name: recipe})
    dep = (rec or {}).get("conflict_depth") or {}
    pb, pa = dep.get("parts") or {}, (dep.get("after") or {}).get("parts") or {}
    tests = {}
    for d in range(4):
        b, a = pb.get(d) or pb.get(str(d)), pa.get(d) or pa.get(str(d))
        if b and a and len(a) == len(b):
            t = mcnemar(b, a)
            tests[d] = {"before": round(b.count("1") / len(b), 4), "after": round(a.count("1") / len(a), 4), **t}
    t0 = tests.get(0)
    if t0 is None:
        verdict = "neoverene"
    elif t0["only_a"] > t0["only_b"] and t0["p"] < 0.05:
        verdict = "hlbka0_pada_aj_s_plnym_postupom"
    else:
        verdict = "hlbka0_drzi_vinnik_je_kratky_postup"
    c.update({"diag_215": verdict, "paused": "diagnostika 215 hotová - kurikulum čaká na rozhodnutie Tvorcu",
              "diag_215_tests": tests})
    log_event({"event": "curriculum_diag_215", "phase": "done", "name": name, "verdict": verdict, "tests": tests,
               "steps": {k: (dep.get("after") or {}).get(k) for k in ("medzikroky_uspesnost", "medzikroky_ciastocne",
                                                                      "medzikroky_zaciatok", "medzikroky_po_hlbkach")}})
    save_state(state)
    return name


def curriculum_compare(state: dict, pend: dict, rec: dict) -> dict:
    """The control against its curriculum attempt on the judge's depth-3 items (both challengers of one champion):
    the control significantly better -> the curriculum is ineffective there: more deep rows in its material."""
    from evo.learning.skills import mcnemar

    c = curriculum_state(state)
    a = ((pend.get("depth") or {}).get("after") or {}).get("parts") or {}
    b = (((rec or {}).get("conflict_depth") or {}).get("after") or {}).get("parts") or {}
    pa, pb = a.get(3) or a.get("3"), b.get(3) or b.get("3")
    t = mcnemar(pa, pb) if pa and pb and len(pa) == len(pb) else None
    if t is None:
        verdict = "neoverene"
    elif t["only_b"] > t["only_a"] and t["p"] < 0.05:
        verdict = "kurikulum_neefektivne"
        c["deep_share"] = min(0.5, round(c.get("deep_share", 0.0) + 0.2, 2))
    else:
        verdict = "kurikulum_nevyvratene"
    out = {"level": pend["level"], "curriculum": pend["name"], "control": (rec or {}).get("recipe"), "test": t,
           "verdict": verdict, "deep_share": c.get("deep_share", 0.0), "date": time.strftime("%Y-%m-%d %H:%M")}
    c.setdefault("pairs", []).append(out)
    log_event({"event": "curriculum_pair", **out,
               "refute": "ak kontrolná skupina prekoná kurikulum na hĺbke 3 (McNemar, rovnaké úlohy), kurikulum je nesprávne"})
    return out


def idle_step(state: dict, world: World, why: str | None = None) -> str | None:
    """4.11 (the Creator agreed: "riaditeľ nesmie stáť"): no hypothesis left (or every one rests) - instead of
    waiting a day, a blend with an older champion never judged on this one (~2 min of the card, no training), else
    a practice of the drive on another open problem. Returns None only when truly nothing is left."""
    fb = further_blend(state)
    if fb is not None:
        name, recipe = fb
        state.setdefault("own_recipes", {})[name] = recipe
        log_event({"event": "idle_blend", "champion": state["champion"]["name"], "name": name, "why": why})
        state["phase"] = "blending an older champion in (nothing else left)"
        attempt(state, world, name)
        save_state(state)
        return f"idle:{name}"
    try:
        what = drive_step(state, world)
    except Exception as exc:                              # the fallback must never break the cycle
        log_event({"event": "idle_drive_failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
        what = None
    if not what:
        try:
            what = fresh_think_step(state, world, why)
        except Exception as exc:                          # the fallback must never break the cycle
            log_event({"event": "self_think_failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
            what = None
    return what or None


def champion_new_to_teacher(state: dict) -> bool:
    return state["champion"]["name"] not in state.get("teacher_tried", {})


def teacher_step(state: dict, world: World) -> str | None:
    """Practice written by the DeepSeek teacher (the Creator 22.10), the counterpart of the core's own (self_step):
    the teacher is shown tasks of the kind the core gets wrong (diagnostic sample; where the core's errors concentrate
    first) and writes new ones; the same external checker as for the core's own tasks keeps only well-formed,
    consistent tasks that are no copies, the answer is worked out by the solver. Its tasks + replay of every other
    skill are the material, the judge decides. Once per champion; recorded as the teacher's, compared with the core's."""
    from evo.engine import abilities
    from evo.learning import drive

    champ = state["champion"]
    done = state.setdefault("teacher_tried", {})
    if champ["name"] in done or not teacher_available(state, world, "teacher_tasks"):
        return None
    pattern = None
    try:
        board = state.get("_champion_board") or {}
        row = next((r for r in reversed(abilities.load()) if r.get("name") == champ["name"]), None)
        metric = ((row or {}).get("board") or board).get("skills/chain/new")
        if metric:
            pats = abilities.diagnose(metric).get("patterns") or []
            pattern = pats[0] if pats else None
    except Exception:
        pattern = None
    out = Path("data/teacher_tasks_v1") / f"{champ['name']}-{state.get('attempts', 0)}"
    try:
        summary = world.teacher_tasks(out, TEACHER_TASKS, TEACHER_REQUESTS, pattern, state.get("attempts", 0))
    except Exception as exc:
        summary = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    if not summary or "kept" not in summary or (summary.get("kept", 0) == 0 and summary.get("lines", 0) == 0):
        teacher_failed(state, "tasks", str((summary or {}).get("error", "no answer from the teacher")))
        fails = state.setdefault("teacher_fails", {})
        fails[champ["name"]] = fails.get(champ["name"], 0) + 1
        if fails[champ["name"]] >= 3:
            done[champ["name"]] = {"date": time.strftime("%Y-%m-%d %H:%M"), "failed": True}
        save_state(state)
        return None
    done[champ["name"]] = {"date": time.strftime("%Y-%m-%d %H:%M"), **{k: v for k, v in summary.items() if k != "pattern"}}
    log_event({"event": "teacher_tasks", "champion": champ["name"], "author": "teacher-deepseek", "pattern": pattern, **summary})
    own = out / "material.jsonl"
    if summary.get("kept", 0) < SELF_MIN or not own.exists():
        save_state(state)
        return None
    replay = drive.build_material([], "practice", seed=state.get("seed", 0))     # every other skill: replay only
    mix = out / "mix"
    mix.mkdir(parents=True, exist_ok=True)
    rows = (replay / "material.jsonl").read_text(encoding="utf-8").splitlines() + own.read_text(encoding="utf-8").splitlines()
    import random as _r
    _r.Random(state.get("seed", 0)).shuffle(rows)
    (mix / "material.jsonl").write_text("\n".join(r for r in rows if r.strip()) + "\n", encoding="utf-8")
    s = drive.STRATEGIES["practice"]
    name = "teacher:chain"
    recipe = {"steps": s["steps"], "teacher": {"author": "teacher-deepseek", "kept": summary.get("kept"), "own_share": summary.get("own_share")},
              "flags": {"--lr": s["lr"], "--bulk-frac": s["bulk"], "--code-frac": "0.03",
                        "--extra-dirs": f"data/teacher_v1,data/web_v1,data/self_v2,data/think_replay_v1,{mix}",
                        "--focus": f"dir:{mix}", "--focus-frac": s["focus"]}}
    rec = attempt(state, world, name, recipes={name: recipe})
    log_event({"event": "teacher", "attempt": rec.get("attempt"), "champion": champ["name"], "author": "teacher-deepseek",
               "help": "učiteľ DeepSeek videl ukážky z diagnostickej vzorky; odpovede počíta riešič; replay ostatných schopností",
               "kept": summary.get("kept"), "own_share": summary.get("own_share"), "yield": summary.get("yield"),
               "accepted": bool(rec.get("released")), "abilities": rec.get("abilities")})
    return f"teacher:{name}"


def drive_step(state: dict, world: World, only=None, author: str | None = None) -> str | None:
    """The autonomous cycle on NOVA's weak and lost abilities (the Creator's conditions 15.10):
    diagnosis (abilities + the core's own error patterns and certainty) -> the problem register (what is open, what
    was tried, what comes back) -> a hypothesis with a prediction -> material made for it -> training -> the judge
    -> the result written to the problem (supported or refuted, side effects, cost) -> the next step.
    A way already tried on a problem is not repeated under the same conditions."""
    from evo.engine import abilities, problems
    from evo.learning import drive

    board = ensure_champion_board(state, world)
    if board is None:
        return None
    confirm = ensure_confirm_board(state, world)
    champ = state["champion"]["name"]
    # the writing ability (7.11) is practised by the core's own writing cycle (self_step), not by the drive's material
    gaps = first_never_right([g for g in abilities.deficits(abilities.load(), champ) if g["metric"] != abilities.WRITING])
    reg = problems.load()
    strategies = list(drive.STRATEGIES)
    for note in problems.sync(reg, champ, board, confirm, gaps, strategies):
        log_event({"event": "problem", "champion": champ, "note": note})
    problems.save(reg)                 # at once: a restart during the attempt must not lose what the register learned
    order = drive.order(state)
    date = time.strftime("%Y-%m-%d %H:%M")
    while True:
        pick = problems.choose(reg, [g for g in gaps if only is None or only(g["metric"])], strategies, order)
        if pick is None:
            problems.save(reg)
            if gaps and not state.setdefault("drive_exhausted", {}).get(champ):
                state["drive_exhausted"][champ] = time.time()
                log_event({"event": "drive_exhausted", "champion": champ, "deficits": [g["metric"] for g in gaps[:8]],
                           "note": "every way of practising failed for the open problems - they are parked until a reason to come back"})
            return None
        metric, strategy = pick
        diag = abilities.diagnose(board[metric])
        p = reg["problems"][metric]
        allowed = [x for x in order if x not in p["tried"] and (x != "focus-errors" or diag.get("patterns"))
                   and (x != "think" or drive.can_think_for(metric)) and not drive.resting(state, x)]
        if not allowed:
            for x in order:                                  # e.g. only focus-errors left and no pattern to aim at
                if x not in p["tried"]:
                    p["tried"].append(x)
                    p["history"].append({"date": date, "champion": champ, "strategy": x,
                                         "skipped": "resting: no win on this line in its last tries" if drive.resting(state, x)
                                         else "no way-writer for thinking" if x == "think" else "no error pattern"})
            problems.park_if_exhausted(p, strategies, champ, date)
            continue
        break
    # who proposes: the core and the programmed rules take turns, so that the register shows whose proposals work
    from evo.engine import initiative

    forced = author
    author, help_used, alternatives = author or state.get("initiative_next", "core-structured"), None, list(allowed)
    intended = author
    ranking: list = []
    teacher_note: dict | None = None
    if author == "teacher-deepseek" and teacher_available(state, world, "teacher_rank"):
        try:
            teacher_note = world.teacher_rank(p, diag, allowed)
        except Exception as exc:
            teacher_failed(state, "proposal", f"{type(exc).__name__}: {exc}")
    if author == "core-structured" and hasattr(world, "core_rank"):
        try:
            ranking = world.core_rank(state["champion"]["checkpoint"], p, diag, allowed)
        except Exception as exc:
            log_event({"event": "initiative_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
    if author == "core-structured" and ranking:
        strategy, alternatives = ranking[0][0], [r[0] for r in ranking]
        help_used = "štruktúrované otázky s dôkazmi z vlastných chýb (pomoc zaznamenaná, výber je jadra)"
    elif author == "teacher-deepseek" and teacher_note and teacher_note.get("cause") in allowed:
        strategy = teacher_note["cause"]
        alternatives = [strategy] + [a for a in allowed if a != strategy]
        help_used = initiative.TEACHER_HELP
    else:
        author, strategy = "programmed", allowed[0]
    if not forced:
        state["initiative_next"] = NEXT_AUTHOR.get(intended, "core-structured")
    fam, name = metric.split("/")[0], metric.split("/")[1]
    primary = f"skills/{name}" if fam == "skills" else "rulelab"
    targets = [primary]
    for g in [g for g in gaps if only is None or only(g["metric"])]:   # other open problems this way has not been tried on
        p = reg["problems"].get(g["metric"])
        f2, n2 = g["metric"].split("/")[0], g["metric"].split("/")[1]
        t = f"skills/{n2}" if f2 == "skills" else "rulelab"
        if p and p["status"] == "open" and strategy not in p["tried"] and t not in targets:
            targets.append(t)
        if len(targets) >= drive.MAX_TARGETS:
            break
    hyp = problems.hypothesis(strategy, metric, diag)
    prop = initiative.proposal(p, metric, strategy, hyp, author, alternatives, help_used)
    if ranking:
        prop["core_ranking"] = ranking
    if author == "teacher-deepseek" and teacher_note:
        prop["teacher"] = {k: teacher_note.get(k) for k in ("why", "rule")}
    pattern = hyp.get("pattern")
    # many ways of asking (the Creator 28.10): every other drive attempt practises 11 forms of the question instead of
    # 4 - the others are the control, so the register shows whether it helps the unknown form (/form abilities)
    from evo.learning import skills as _skills

    wide = (state["attempts"] + 1) % 2 == 1
    material = drive.build_material(targets, strategy, seed=state["attempts"] + 1, pattern=pattern,
                                    pattern_target=primary if pattern else None,
                                    forms=_skills.WIDE_FORMS if wide else None)
    rname, rec = drive.recipe(targets, strategy, material, wide=wide)
    rec["forms"] = "wide" if wide else "train"
    state.setdefault("own_recipes", {})[rname] = rec
    log_event({"event": "drive", "champion": champ, "problem": metric, "targets": targets, "strategy": strategy,
               "proposal": prop, "hypothesis": hyp.get("cause"), "prediction": hyp.get("prediction"), "diagnosis": diag,
               "forms": rec["forms"],
               "deficits": [{k: g[k] for k in ("metric", "kind", "now") if k in g} for g in gaps[:6]]})
    state["phase"] = "improving an ability"
    state.pop("_last_board", None)
    attempt(state, world, rname)
    last = (state.get("history") or [{}])[-1]
    chall = state.pop("_last_board", None)
    crashed = last.get("recipe") == rname and last.get("rc") not in (0, None)
    if crashed:
        crashes = state.setdefault("drive_crashes", {}).setdefault(champ, {})
        key = f"{metric}:{strategy}"
        crashes[key] = crashes.get(key, 0) + 1
        crashed = crashes[key] < 2                       # two crashes of the same way: it counts as tried
    in_targets = [m for m in board if (f"skills/{m.split('/')[1]}" if m.startswith("skills") else "rulelab") in targets]
    for m in in_targets:
        if m not in reg["problems"] or reg["problems"][m]["status"] != "open":
            continue
        entry = {"date": date, "champion": champ, "strategy": strategy, "targets": targets, "material": str(material),
                 "hypothesis": hyp if m == metric else {"cause": f"(spolu s {metric}) " + hyp.get("cause", "")},
                 "proposal": prop if m == metric else {**prop, "cannot_do": f"(spolu s {metric}) " + prop["cannot_do"]},
                 "steps": rec["steps"], "hours": last.get("hours"), "before": board[m]["accuracy"],
                 "after": (chall or {}).get(m, {}).get("accuracy"), "accepted": bool(last.get("released")),
                 "released": last.get("released"), "crashed": crashed,
                 "side_effects": (last.get("abilities") or {}).get("worse", []),
                 "verdict_reasons": ((last.get("verdict") or {}).get("reasons") or [])[:3]}
        problems.record(reg, m, entry, strategies, champ)
        log_event({"event": "experiment", "problem": m, "strategy": strategy, "supported": entry.get("supported"),
                   "before": entry["before"], "after": entry["after"], "accepted": entry["accepted"], "crashed": crashed})
    problems.save(reg)
    return f"drive:{rname}"


MAX_ATTEMPT_STEPS = 24000   # training steps x clones of one attempt, for recipes that never won on this line (patch 156)
RECENT_WIN_DAYS = 3.0       # 3.11 (patch 158): only a win this recent counts - an old one gives no unlimited card time
FAMILY_REST_AFTER = 2       # the Creator 3.11: two failures of a recipe family without a new win -> it rests ...
FAMILY_REST_H = 48.0        # ... this long and needs a new hypothesis (drives, blends and the core's own tasks excepted)
# The Creator 15.11 ("súhlasím s 2kou"): attempts the judge refused only by a rule the Creator changed since are no
# failure of their family. 1060 (think-chain on v58): chains after thinking 0.69 -> 0.974, set aside because 1 of its
# 162 traps was lost (patch 194 changed that) - with 1063 it put think-chain to rest for 48 h.
OLD_RULE_ATTEMPTS = {1060}


def _family(name: str) -> str:
    name = re.sub(r"^hyp:", "", str(name or ""))
    return "blend" if name.startswith("blend:") else name.split("~")[0]


def _age_h(h: dict, now: float) -> float:
    try:
        return (now - time.mktime(time.strptime(str(h.get("date")), "%Y-%m-%d %H:%M"))) / 3600
    except Exception:
        return float("inf")


def recent_family_win(state: dict, name: str, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    line = re.sub(r"-v\d+$", "", state["champion"]["name"])
    return any(h.get("released") and _family(h.get("recipe")) == _family(name) and _age_h(h, now) <= RECENT_WIN_DAYS * 24
               and re.sub(r"-v\d+$", "", str(h.get("champion") or "")) == line for h in state.get("history", []))


def family_resting(state: dict, name: str, now: float | None = None) -> bool:
    """Two failures of a recipe family in a row on the champion's line, no win since: it rests FAMILY_REST_H after its
    last try (3.11: average-of-5 at 12000 steps three times a day, ~9 h of the card, nothing accepted)."""
    # 13.11 (the Creator: "tak to vykonaj"): blends (all of them one family) and drives rest like every recipe; ~40
    # blends in a row on 12.11 and every drive of the night were refused. The core's own practice keeps its own rhythm.
    if str(name).startswith("self:"):
        return False
    now = time.time() if now is None else now
    line = re.sub(r"-v\d+$", "", state["champion"]["name"])
    fails, last = 0, None
    for h in reversed(state.get("history", [])):
        if _family(h.get("recipe")) != _family(name) or re.sub(r"-v\d+$", "", str(h.get("champion") or "")) != line:
            continue
        if h.get("released"):
            return False
        if h.get("rc") not in (0, None):
            continue                                      # a crash is not a judged failure
        if h.get("attempt") in OLD_RULE_ATTEMPTS:
            continue                                      # refused by a rule that no longer holds
        fails += 1
        last = h if last is None else last
        if fails >= FAMILY_REST_AFTER:
            return _age_h(last, now) < FAMILY_REST_H
    return False


def capped_recipe(state: dict, name: str, recipe: dict) -> dict:
    """3.11: average-of-5 at 12000 steps took ~3.5 h of the card for -0.1 % text and was refused (as were the ones
    before it). A recipe family without a win on the champion's line trains at most MAX_ATTEMPT_STEPS in total;
    drives, generations and the collective are not touched."""

    if "drive" in recipe or recipe.get("collective") or not recipe.get("steps"):
        return recipe
    clones = int(recipe.get("soup") or 1)
    if int(recipe["steps"]) * clones <= MAX_ATTEMPT_STEPS:
        return recipe
    if recent_family_win(state, name):
        return recipe
    return {**recipe, "steps": max(1000, MAX_ATTEMPT_STEPS // clones), "capped_from": int(recipe["steps"])}


def attempt(state: dict, world: World, name: str, smoke: bool = False, recipes: dict | None = None) -> dict:
    """Train one challenger with recipe `name`, judge it, release it if accepted."""
    release = getattr(world, "release_gpu", None)
    if release:
        release()                                   # what judging and probation cached on the card goes back first
    recipe = (recipes or all_recipes(state))[name]
    champ = state["champion"]
    capped = capped_recipe(state, name, recipe)
    if capped is not recipe:
        recipe = capped
        log_event({"event": "capped", "recipe": name, "steps": recipe["steps"], "note": "no win on this line - long attempt shortened"})
    state["seed"] += 1
    n = state["attempts"] + 1
    out = DIR / "challengers" / f"attempt-{n}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    weak = weakest_language(champ.get("scores"))
    rec: dict[str, Any] = {"attempt": n, "recipe": name, "champion": champ["name"], "date": time.strftime("%Y-%m-%d %H:%M"),
                           "start": champ["checkpoint"], "steps": recipe.get("steps"), "flags": recipe.get("flags"),
                           "clones": recipe.get("soup") or (5 if recipe.get("collective") else 1)}
    memory = [] if recipe.get("collective") else memory_flags(champ["checkpoint"], n, 30 if smoke else int(recipe.get("steps") or 0), recipe)
    rec["memory"] = "anchor" if memory else "control"
    state["current"] = {"what": "attempt", "recipe": name, "since": time.time()}
    save_state(state)
    t0 = time.time()
    challenger: str | None = None
    if recipe.get("collective"):
        world.wait_side()
        world.unload_teachers()
        run = f"director-{n}"
        rc, tail = world.run([PY, "-m", "evo.collective.collective_v2", "--name", run, "--base", champ["checkpoint"], "--steps",
                              str(30 if smoke else recipe["steps"]), "--rounds", str(1 if smoke else recipe["rounds"]),
                              "--core-candidates", "[]", "--baseline-rounds", "0", "--max-hours", "5"], timeout_h=6)
        subprocess.run(["pkill", "-f", "evo.collective.agent"], capture_output=True)
        run_dir = Path("evo/collective/runs") / run
        challenger = collective_challenger(run_dir, champ["checkpoint"]) if rc == 0 else None
        rec["note"] = "the nodes kept the base" if rc == 0 and challenger is None else ""
    elif recipe.get("blend"):                           # no training: blended with an older champion (patch 158)
        b = recipe["blend"]
        rc, tail = 0, ""
        try:
            world.interpolate(champ["checkpoint"], str(Path(f"evo/releases/{b['with']}/nova_model_fp32.pt")), float(b["a"]), out)
        except Exception as exc:
            rc, tail = 1, f"{type(exc).__name__}: {exc}"[:300]
        challenger = str(out) if rc == 0 and out.exists() else None
        rec["blend"] = b
    elif recipe.get("soup"):
        side = side_command(state, world)
        if side:
            world.start_side(side)
        parts, rc, tail = [], 0, ""
        for i in range(int(recipe["soup"])):
            part = out.with_name(f"attempt-{n}-clone{i}.pt")
            rc, tail = world.run(train_command(recipe, champ["checkpoint"], part, state["seed"] * 10 + i, weak, trained=champ.get("recipe"),
                                               memory=memory),
                                 timeout_h=recipe["steps"] / 9000 + 0.8)
            if rc != 0 or not part.exists():
                rc = rc or 1
                break
            parts.append(str(part))
        if rc == 0 and len(parts) >= 2:
            world.average(parts, out)
        for f in out.parent.glob(f"attempt-{n}-clone*.pt"):
            f.unlink(missing_ok=True)
        challenger = str(out) if rc == 0 and out.exists() else None
    else:
        init: str | None = champ["checkpoint"]
        early = None
        edited = out.with_name(f"attempt-{n}-init.pt")
        if recipe.get("surgery"):                      # change its own structure first; the copy starts out identical
            init = world.surgery(champ["checkpoint"], recipe["surgery"], edited, state["seed"])
            rec["surgery"] = recipe["surgery"]
        if init is None:
            rc, tail = 1, "this change of structure is not possible for the champion (size limit or range)"
            rec["note"] = tail
        else:
            if not smoke:
                side = side_command(state, world)
                if side:
                    world.start_side(side)
            if recipe.get("trainer") == "package":
                cmd = package_command(recipe, init, out, state["seed"], 30 if smoke else None)
            elif recipe.get("trainer") == "copy":
                rec["help"] = "vonkajší návrh stavby (blok kopírovania 5.11); učenie bez vedenia"
                cmd = copy_command(recipe, init, out, state["seed"], 30 if smoke else None)
            elif recipe.get("trainer") == "retrieval":
                rec["help"] = "vonkajšia pomoc: vedenie pozornosti modulu vyhľadávania (4.11), nie vlastná práca jadra"
                cmd = retrieval_command(recipe, init, out, state["seed"], 30 if smoke else None)
            else:
                cmd = train_command(recipe, init, out, state["seed"], weak, 30 if smoke else None, trained=champ.get("recipe"),
                                    memory=memory)
            if recipe.get("probe_at") and recipe.get("trainer") == "package" and not smoke:
                rc, tail, early = staged_training(state, world, recipe, cmd, out, rec)
            else:
                rc, tail, early = (*world.run(cmd, timeout_h=recipe["steps"] / 9000 + 0.8), None)
        edited.unlink(missing_ok=True)
        stats = Path(f"{out}.agem.json")
        if stats.exists():                             # patch 227: how often the projection cut the step
            try:
                rec["agem"] = json.loads(stats.read_text(encoding="utf-8"))
            except ValueError:
                pass
            stats.unlink(missing_ok=True)
        challenger = str(out) if rc == 0 and out.exists() and not early else None
        if early:                                      # patch 225: an anchor fell at a pause - the rest is not trained
            rec["probe"] = early
            rec["verdict"] = {"accept": False, "reasons": [f"sonda po {early['at_step']} krokoch: kotva padla: "
                                                           + ", ".join(early["fell"]) + " - zvyšok krokov sa netrénoval"]}
            rec["judge_skipped"] = True
        if challenger and recipe.get("merge") and hasattr(world, "interpolate"):
            try:                                       # blended back with the champion it started from (1.11)
                world.interpolate(champ["checkpoint"], challenger, float(recipe["merge"]), Path(challenger))
                rec["merge"] = float(recipe["merge"])
            except Exception as exc:
                rec["merge_error"] = f"{type(exc).__name__}: {exc}"[:300]
    rec.update({"rc": rc, "hours": round((time.time() - t0) / 3600, 2), "weak": weak})
    failed = rc != 0
    gain = 0.0
    cmp = None
    skip = False
    if challenger and recipe.get("probe") and not smoke and hasattr(world, "probe"):
        try:                                           # patch 224: the probe of the class before the judge
            rec["probe"] = class_probe(state, world, challenger, recipe["probe"])
        except Exception as exc:
            rec["probe"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        pr = rec["probe"]
        if not pr.get("error") and not pr.get("judge"):
            skip = True
            why = ("kotva alebo sused významne horší: " + ", ".join(pr["fell"])) if pr.get("fell") else "trieda sa nepohla"
            rec["verdict"] = {"accept": False, "reasons": [f"sonda pred sudcom: {why} - pokus zahodený, sudca nemeraný"]}
            rec["judge_skipped"] = True
    lam = None
    if challenger and not skip and recipe.get("probe") and not smoke and hasattr(world, "lamps"):
        lam = class_lamps(state, world, champ, challenger, recipe["probe"].get("class"))   # patch 234: the judge's gate
    lk = {"lamps": lam} if lam is not None else {}
    if challenger and not skip:
        try:
            cmp = None
            if not smoke and hasattr(world, "abilities") and hasattr(world, "judge_staged"):
                # 13.11 (the Creator): first the text; the abilities are measured only when they can still decide
                got: dict = {}

                def measure_abilities():
                    got["cmp"] = ability_compare(state, world, challenger)
                    return got["cmp"]

                v = world.judge_staged(champ["checkpoint"], challenger, measure_abilities, **lk)
                cmp = got.get("cmp")
                if v.get("abilities_skipped"):
                    rec["abilities_skipped"] = True
                if cmp is not None:
                    rec["abilities"] = {"better": cmp["better"], "worse": cmp["worse"]}
                    keep_ability_metrics(rec, cmp)
            else:
                if not smoke and hasattr(world, "abilities"):
                    cmp = ability_compare(state, world, challenger)
                    if cmp is not None:
                        rec["abilities"] = {"better": cmp["better"], "worse": cmp["worse"]}
                        keep_ability_metrics(rec, cmp)
                v = world.judge(champ["checkpoint"], challenger, abilities=cmp, **lk) if cmp is not None else world.judge(champ["checkpoint"], challenger, **lk)
            v = text_anchor_check(state, v)
            rec["verdict"] = {k: v[k] for k in ("accept", "reasons", "decision", "vault", "code", "creator") if k in v}
            rec["sets"] = {k: [s["before"], s["after"], s["percent"]] for k, s in v["sets"].items()}
            if lam is not None:
                rec["lamps"] = {"gate": v.get("lamps"), "challenger": lamps_summary(lam.get("challenger")),
                                "champion": lamps_summary(lam.get("champion")), "decides": True}
            elif not smoke:
                lamps_beside(state, world, champ, challenger, rec)    # patch 233: after the verdict, deciding nothing
            gain = v["decision"]["gain_percent"] if v["accept"] else 0.0
            if v["accept"] and not smoke:
                new = world.release_name(champ["name"], v.get("params"))
                released = world.release(new, challenger)
                if released:
                    state["champion"] = {"name": new, "checkpoint": released, "since": time.time(),
                                         **{k: champ[k] for k in ("override", "recipe", "candidate", "group", "state_kb", "class") if k in champ},
                                         "polish": list(champ.get("polish", [])) + [name]}
                    state["releases"].append(new)
                    state["accepted"] += 1
                    rec["released"] = new
                    # on probation: checked once more on text no decision has used; worst case it steps back
                    state["probation"] = {"name": new, "recipe": name, "gain": gain, "path": v.get("path", "text"),
                                          "tolerance_loss": ability_tolerance_loss(v),
                                          "previous": {k: champ[k] for k in ("name", "checkpoint", "scores") if k in champ}}
                    keep_board(state, new, released)
                    if cmp is not None:          # patch 208: what the new champion gained, kept and gave up
                        from evo.engine import abilities as _A
                        rec["champion_diff"] = _A.champion_diff(cmp)
                        log_event({"event": "champion_diff", "champion": new, "previous": champ["name"],
                                   **rec["champion_diff"]})
                        depth_history(state, new, cmp.get("depth"))
                    if recipe.get("drive"):
                        st = recipe["drive"]["strategy"]
                        state.setdefault("drive_wins", {})[st] = int(state.get("drive_wins", {}).get(st, 0)) + 1
                else:
                    rec["note"] = "accepted, but the release failed"
                    failed = True
        except Exception as exc:  # a broken judge must never promote anything
            rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
            failed = not _broken(exc)          # a broken constitution is not the recipe's fault
            if _broken(exc):
                halt(state, str(exc))
    elif failed:
        rec["tail"] = tail[-500:]
    if recipe.get("refute") or recipe.get("cause") or name.startswith("hyp:"):
        rec["hypothesis"] = hyp_conclusion(recipe, rec)       # 23.11: an old hypothesis too ("bez_podmienky", not None)
    if challenger and recipe.get("topic") and not smoke:
        # the topic's own exam before and after (it informs the report; the judge above decided)
        rec["topic"] = recipe["topic"]
        world.run([PY, "-m", "evo.learning.topics", "exam", recipe["topic"], "--before", champ["checkpoint"], "--after", challenger,
                   "--tokenizer", str(world.dataset / "tokenizer.json") if hasattr(world, "dataset") else "",
                   "--store", str(DIR / "topics.json")], timeout_h=0.5)
    if challenger and cmp is not None and not smoke and SHADOW_DRIFT:
        try:                                           # patch 218: the shadow decides nothing and may not stop anything
            from evo.engine import shadow_drift
            shadow_drift.run(state, world, rec, challenger, cmp, champ["name"])
        except Exception as exc:
            log_event({"event": "shadow_drift_failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
    if challenger and cmp is not None and not smoke and FOUNDATION:
        try:                                           # patch 219: the foundation, reported, never judged
            from evo.engine import foundation
            foundation.run(state, world, rec, challenger, champ)
        except Exception as exc:
            log_event({"event": "foundation_failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
    if challenger and Path(challenger).exists() and recipe.get("keep_on_fall") and not rec.get("released"):
        kept = DIR / "kept" / f"{name.replace(':', '_')}.pt"      # patch 227 (the Creator): never deleted, whatever
        kept.parent.mkdir(parents=True, exist_ok=True)            # the probe or the judge said
        shutil.copy(challenger, kept)
        rec["kept"] = str(kept)
    if challenger and Path(challenger).exists() and str(Path(challenger).parent) == str(out.parent):
        Path(challenger).unlink(missing_ok=True)       # released weights live in evo/releases; challengers are thrown away
    if recipe.get("collective"):
        for f in (Path("evo/collective/runs") / f"director-{n}").glob("*.pt"):
            f.unlink(missing_ok=True)
    state["attempts"] = n
    if not state.get("halted") and not smoke:
        seen = (rec.get("verdict") or {}).get("decision", {}).get("gain_percent")
        outcome = ("accepted" if rec.get("released") else "impossible" if str(rec.get("note", "")).startswith("this change of structure")
                   else "failed" if failed else "rejected")
        remember(state, champ["name"], name, outcome, seen)
    if not state.get("halted"):
        record(state, name, gain, failed)
        made = learn_from(state, name, bool(rec.get("released")))
        if made:
            rec["new_recipe"] = made
    if rec.get("released"):
        state["rejected_in_a_row"] = 0
    elif not failed and not state.get("halted"):
        state["rejected_in_a_row"] += 1
    state["history"] = (state["history"] + [rec])[-200:]
    state["current"] = None
    save_state(state)
    log_event({"event": "attempt", **rec})
    return rec


def challenge(state: dict, world: World, checkpoint: str, label: str = "external") -> dict:
    """A model made elsewhere (a collective core, a confirmed new core) asks for the title: the judge decides."""
    champ = state["champion"]
    rec: dict[str, Any] = {"attempt": state["attempts"], "recipe": label, "champion": champ["name"],
                           "date": time.strftime("%Y-%m-%d %H:%M"), "rc": 0, "challenger": checkpoint}
    try:
        v = world.judge(champ["checkpoint"], checkpoint)
        rec["verdict"] = {k: v[k] for k in ("accept", "reasons", "decision", "vault", "code", "creator") if k in v}
        rec["sets"] = {k: [s["before"], s["after"], s["percent"]] for k, s in v["sets"].items()}
        if v["accept"]:
            new = world.release_name(champ["name"])
            released = world.release(new, checkpoint)
            if released:
                state["champion"] = {"name": new, "checkpoint": released, "since": time.time()}
                state["releases"].append(new)
                state["accepted"] += 1
                state["rejected_in_a_row"] = 0
                rec["released"] = new
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
        if _broken(exc):
            halt(state, str(exc))
    state["history"] = (state["history"] + [rec])[-200:]
    save_state(state)
    log_event({"event": "challenge", **rec})
    return rec


def probation_step(state: dict, world: World) -> str:
    """The newest champion once more against its predecessor, on fresh text. Significantly worse -> step back."""
    pr = state["probation"]
    state["probation"] = None
    champ = state["champion"]
    if champ["name"] != pr["name"]:
        return "probation:skipped"
    try:
        r = world.probation(pr["previous"]["checkpoint"], champ["checkpoint"], len(state["releases"]))
    except Exception as exc:
        log_event({"event": "probation_error", "name": pr["name"], "error": f"{type(exc).__name__}: {exc}"[:300]})
        save_state(state)
        return "probation:error"
    # the whole interval says: worse than before (a champion accepted for a new ability may be worse on text by
    # at most the constitution's tolerance - it steps back only beyond it)
    back = r.get("n", 0) > 0 and r["lo"] > float(pr.get("tolerance_loss", 0.0) if pr.get("path") == "abilities" else 0.0)
    rec = {"event": "probation", "name": pr["name"], "previous": pr["previous"]["name"], "result": r, "reverted": back}
    if back:
        state["champion"] = dict(pr["previous"])
        state.setdefault("reverted", []).append(pr["name"])
        remember(state, pr["previous"]["name"], pr["recipe"], "reverted", float(pr.get("gain", 0.0)))
        state["rejected_in_a_row"] += 1
        s = recipe_stats(state, pr["recipe"])                      # the recipe loses the credit it got
        s["gain"] = max(0.0, s["gain"] - float(pr.get("gain", 0.0)))
        state["history"] = (state["history"] + [{"attempt": state["attempts"], "recipe": pr["recipe"], "date": time.strftime("%Y-%m-%d %H:%M"),
                                                 "rc": 0, "reverted": pr["name"], "probation": r}])[-200:]
    save_state(state)
    log_event(rec)
    release = getattr(world, "release_gpu", None)
    if release:
        release()
    return "probation:reverted" if back else "probation:kept"


# ------------------------------------------------------------------ next generation

def replay_recipe(state: dict, name: str) -> dict | None:
    """A drive recipe is made for one diagnosis and is not kept among the recipes; to replay it (polish of a new
    generation) take the steps and flags of the accepted attempt that used it - if its material is still on disk.
    21.10: the 88M was polished without the 6 drive steps of 53M-v13, so it never practised what v13 had just learned
    (flaw/new 0.93) and the judge refused it for exactly that one ability."""
    for h in reversed(state.get("history", [])):
        if h.get("recipe") == name and h.get("released") and h.get("flags") and h.get("steps"):
            flags = dict(h["flags"])
            dirs = [x for v in flags.values() if isinstance(v, str) for x in v.replace("dir:", "").split(",") if "drive_v1" in x]
            if all(Path(x).exists() for x in dirs):
                return {"steps": int(h["steps"]), "flags": flags, "replayed_from": h.get("attempt")}
            return None
    return None


def polish(state: dict, world: World, checkpoint: str, names: list[str], tag: str, trained: dict | None = None) -> str | None:
    """Give a freshly trained generation the same finishing the champion got: the recipes that were accepted since
    the champion's own generation, replayed in order. Without it a new core is compared raw with a polished one.

    Only recipes that train a single model or average clones are replayed (no surgery, no collective)."""
    recipes = all_recipes(state)
    weak = weakest_language(state["champion"].get("scores"))
    out_dir = DIR / "challengers"
    out_dir.mkdir(parents=True, exist_ok=True)
    current = checkpoint
    for k, name in enumerate(names):
        recipe = recipes.get(name) or replay_recipe(state, name)
        if not recipe or recipe.get("collective") or recipe.get("surgery") or recipe.get("blend"):
            continue
        state["seed"] += 1
        out = out_dir / f"polish-{tag}-{k}.pt"
        if recipe.get("soup"):
            parts = []
            for i in range(int(recipe["soup"])):
                part = out_dir / f"polish-{tag}-{k}-clone{i}.pt"
                rc, _ = world.run(train_command(recipe, current, part, state["seed"] * 10 + i, weak, trained=trained),
                                  timeout_h=recipe["steps"] / 9000 + 0.8)
                if rc != 0 or not part.exists():
                    break
                parts.append(str(part))
            if len(parts) >= 2:
                world.average(parts, out)
            for f in out_dir.glob(f"polish-{tag}-{k}-clone*.pt"):
                f.unlink(missing_ok=True)
        else:
            world.run(train_command(recipe, current, out, state["seed"], weak, trained=trained), timeout_h=recipe["steps"] / 9000 + 0.8)
        if not out.exists():
            return None
        current = str(out)
    return current if current != checkpoint else None


def grow_judge(state: dict, world: World, champ: dict, challenger: str, rec: dict, key: str) -> dict:
    """A new generation is judged like every other challenger: text AND the whole abilities suite, item by item
    (the same judge, the same rules of the constitution) - a bigger core that writes better text but can do less
    is not better."""
    state.pop("_last_board", None)
    cmp = None
    if hasattr(world, "abilities"):
        try:
            cmp = ability_compare(state, world, challenger)
        except Exception as exc:                     # without the measurement the judge decides on text alone
            rec[key + "_error"] = f"{type(exc).__name__}: {exc}"[:300]
    if cmp is not None:
        rec[key] = {"better": cmp["better"], "worse": cmp["worse"]}
        v = world.judge(champ["checkpoint"], challenger, abilities=cmp)
    else:
        v = world.judge(champ["checkpoint"], challenger)
    return text_anchor_check(state, v)


def grow_step(state: dict, world: World, hours: float = 3.0, ladder: list[dict] | None = None) -> dict | None:
    """Train the next (bigger) generation for one segment; when it is finished, let the judge decide."""
    ladder = load_ladder() if ladder is None else ladder
    g = state.get("grow")
    if g is None:
        nxt = next((s for s in ladder if s["line"] not in state["grown"]), None)
        if nxt is None:
            return None
        g = state["grow"] = {**nxt, "since": time.time(), "segments": 0}
        log_event({"event": "grow_start", "line": g["line"], "override": g["override"]})
    state["current"] = {"what": "grow", "line": g["line"], "since": time.time()}
    save_state(state)
    side = side_command(state, world)
    if side:
        world.start_side(side)
    # patch 239 (the Creator 2.12 10:47): web_val False - a line on other data (170M: English) is selected on its own
    # validation only, not on the mixed web validation of the older lines
    rc, tail = world.run([PY, "-m", "evo.engine.train_line", "--name", g["line"], "--config-override", json.dumps(g["override"]),
                          "--total-steps", str(g["steps"]), "--max-hours", str(hours), "--bulk-frac", str(g.get("bulk_frac", 0.95)),
                          "--code-frac", str(g.get("code_frac", 0.03)),
                          ] + ([] if g.get("web_val") is False else ["--val-extra-dir", str(world.web_dir)])
                         + (["--lr", str(g["lr"])] if g.get("lr") else [])
                         + (["--compile"] if g.get("compile") else []) + (["--carry", str(g["carry"])] if g.get("carry") else [])
                         + (["--carry-share", str(g["carry_share"])] if g.get("carry") and g.get("carry_share") else [])
                         + (["--batch-size", str(g["batch_size"])] if g.get("batch_size") else [])
                         + [a for k, f in (("accum", "--accum"), ("patience", "--patience"), ("warmup", "--warmup"),
                                           ("eval_every", "--eval-every"), ("save_every", "--save-every"),
                                           ("bulk_dir", "--bulk-dir"), ("extra_dirs", "--extra-dirs"), ("val_npy", "--val-npy"))
                            if g.get(k) for a in (f, str(g[k]))]
                         + (["--teacher", str(g["teacher"]), "--teacher-until", str(g.get("teacher_until") or int(0.3 * g["steps"])),
                             "--teacher-weight", str(g.get("teacher_weight", 0.5))] if g.get("teacher") and Path(str(g["teacher"])).exists() else []),
                         timeout_h=hours + 1.0)
    g["segments"] += 1
    st_file = Path("evo/lines") / g["line"] / "state.json"
    line = json.loads(st_file.read_text()) if st_file.exists() else {}
    g.update({"steps_done": line.get("steps_done", 0), "best_val": line.get("best_val"), "last_rc": rc})
    rec: dict[str, Any] = {"event": "grow_segment", "line": g["line"], "rc": rc, "steps_done": g["steps_done"], "best_val": g["best_val"]}
    if rc != 0:
        g["fails"] = g.get("fails", 0) + 1
        rec["tail"] = tail[-400:]
        if g["fails"] >= 3:                                   # this size does not run here: give it up
            state["grown"].append(g["line"])
            state["grow"] = None
            rec["given_up"] = True
    else:
        g["fails"] = 0
    if line.get("finished") and line.get("best_checkpoint") and state.get("grow") and g.get("hold_judge"):
        # patch 238: a line the Creator holds (170M, 1.12): finished, NOT judged or released by the loop - it waits for
        # the Creator's sentence (the judge's sets and the size exception); the card goes on with the rest
        rec["held"] = g["hold_judge"]
        state["grown"].append(g["line"])
        state["grow"] = None
    elif line.get("finished") and line.get("best_checkpoint") and state.get("grow"):
        champ = state["champion"]
        try:
            # identity first: a core whose state grows with the text is not NOVA, whatever its loss
            ident = world.identity(line["best_checkpoint"])
            if ident:
                rec["identity"] = {k: ident[k] for k in ("pass", "class", "state_kb", "growth_bytes_per_token") if k in ident}
            if ident and not ident.get("pass"):
                v = {"accept": False, "reasons": [f"identity test failed: class {ident.get('class')}, the state grows by "
                                                  f"{ident.get('growth_bytes_per_token')} bytes per token"]}
            else:
                v = grow_judge(state, world, champ, line["best_checkpoint"], rec, "abilities_raw")
            rec["verdict"] = {k: v[k] for k in ("accept", "reasons", "decision", "vault", "code", "creator", "path") if k in v}
            winner, polished_with = line["best_checkpoint"], []
            trained = {k: g[k] for k in ("steps", "lr", "compile", "carry", "carry_share", "batch_size", "accum") if g.get(k)}
            if not v["accept"] and not (ident and not ident.get("pass")) and champ.get("polish"):
                # the champion was polished after its own generation (its drive practice included): the new core gets
                # the same before the last word
                better = polish(state, world, line["best_checkpoint"], champ["polish"], g["line"], trained)
                if better:
                    v2 = grow_judge(state, world, champ, better, rec, "abilities")
                    rec["verdict_raw"], polished_with = rec["verdict"], list(champ["polish"])
                    rec["verdict"] = {k: v2[k] for k in ("accept", "reasons", "decision", "vault", "code", "creator", "path") if k in v2}
                    rec["polished_with"] = polished_with
                    v, winner = v2, better
            if v["accept"]:
                name = f"{g['line']}-v1"
                released = world.release(name, winner)
                if released:
                    state["champion"] = {"name": name, "checkpoint": released, "since": time.time(), "override": g.get("override"),
                                         "recipe": trained, "polish": polished_with,
                                         **{k: g[k] for k in ("candidate", "group") if g.get(k)},
                                         **({"state_kb": ident["state_kb"], "class": ident.get("class")} if ident else {})}
                    state["releases"].append(name)
                    state["accepted"] += 1
                    state["rejected_in_a_row"] = 0
                    rec["released"] = name
                    keep_board(state, name, released)        # the new core's abilities: the register follows it
                    # the same rules as every other champion (the Creator 16.10): on probation, checked once more
                    # on text no decision has used - worst case it steps back to the old champion
                    state["probation"] = {"name": name, "recipe": f"grow:{g['line']}", "gain": (v.get("decision") or {}).get("gain_percent", 0.0),
                                          "path": v.get("path", "text"), "tolerance_loss": ability_tolerance_loss(v),
                                          "previous": {k: champ[k] for k in ("name", "checkpoint", "scores") if k in champ}}
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
            if _broken(exc):                   # keep the finished generation: it is judged again once the Creator has looked
                halt(state, str(exc))
                log_event(rec)
                return rec
        for f in (DIR / "challengers").glob(f"polish-{g['line']}-*.pt") if (DIR / "challengers").exists() else []:
            f.unlink(missing_ok=True)
        state["grown"].append(g["line"])
        state["grow"] = None
        if not rec.get("released"):
            state["rejected_in_a_row"] = 0                     # the champion stays; go back to learning attempts
    state["current"] = None
    save_state(state)
    log_event(rec)
    return rec


# ------------------------------------------------------------------ report (for the Creator, in Slovak)

PHASES = {"generation": "trénuje novú generáciu", "improving the champion": "skúša zlepšiť šampióna",
          "exploring": "sám meria (šum, kandidát na novú stavbu jadra)",
          "waiting for a new hypothesis": "čaká na novú hypotézu (všetko známe je vyskúšané; raz denne skúsi učenie na nových textoch)",
          "collecting material for a topic": "zbiera látku na tému (uč sa <téma>)", "learning a topic": "učí sa tému (uč sa <téma>)"}


def note_progress(state: dict, now: float | None = None) -> None:
    """Remember the champion's numbers once per champion: progress is a vector, not one number."""
    c = state["champion"]
    s = c.get("scores") or {}
    log = state.setdefault("progress", [])
    if not s or any(p["name"] == c["name"] for p in log):
        return
    log.append({"name": c["name"], "time": time.time() if now is None else now, "dataset": s.get("dataset"), "web": s.get("web"),
                "code": s.get("code"), "state_kb": c.get("state_kb"), "class": c.get("class")})


def progress_lines(state: dict, now: float) -> list[str]:
    """Quality, code and state against the first champion and against a week ago (lower loss = better)."""
    log = state.get("progress") or []
    if len(log) < 2:
        return []

    def line(label: str, a: dict, b: dict) -> str:
        parts = []
        for key, name in (("dataset", "strata dataset"), ("web", "strata web")):
            if a.get(key) and b.get(key):
                parts.append(f"{name} {100 * (b[key] / a[key] - 1):+.2f} %")
        if a.get("code") is not None and b.get("code") is not None:
            parts.append(f"programovanie {a['code']} → {b['code']}")
        if a.get("state_kb") and b.get("state_kb"):
            parts.append(f"stav {a['state_kb']:.0f} → {b['state_kb']:.0f} kB")
        return f"{label} ({a['name']} → {b['name']}): " + ", ".join(parts)

    out = [line("Pokrok od prvého modelu", log[0], log[-1])]
    week = [p for p in log if p["time"] <= now - 7 * 86400]
    if week and week[-1]["name"] not in (log[0]["name"], log[-1]["name"]):
        out.append(line("Pokrok za posledných 7 dní", week[-1], log[-1]))
    return out


def report(state: dict, now: float | None = None) -> str:
    now = time.time() if now is None else now
    c = state["champion"]
    s = c.get("scores") or {}
    days = (now - state["started"]) / 86400
    L = [f"NOVA: hlásenie riaditeľa ({time.strftime('%Y-%m-%d %H:%M', time.localtime(now))})", ""]
    if state.get("halted"):
        L += [f"ZASTAVENÉ {state['halted']['date']}: ústava nesedí ({state['halted']['reason']}). Nič sa nevydáva, čaká sa na tvorcu.", ""]
    L += [
         f"Súčasný model (šampión): {c['name']}",
         f"Riaditeľ beží {days:.1f} dňa; bez zásahu zvonka {(now - (state['interventions'][-1]['time'] if state['interventions'] else state['started'])) / 86400:.1f} dňa "
         f"(zásahov spolu: {len(state['interventions'])})",
         f"Pokusy o zlepšenie: {state['attempts']}, prijaté: {state['accepted']}, odmietnuté za sebou: {state['rejected_in_a_row']} (pri {PLATEAU} sa začne generácia od nuly)",
         f"Vydania: {', '.join(state['releases'])}"]
    if state.get("phase"):
        L.insert(3, f"Stav riaditeľa: {PHASES.get(state['phase'], state['phase'])}"
                    + (f"; vlastných meraní: {state['explored']}" if state.get("explored") else ""))
    L += progress_lines(state, now)
    if s:
        L.append(f"Strata na odloženom texte: dataset {s.get('dataset')}, web {s.get('web')}; programovanie {s.get('code')}/79; "
                 f"pozná tvorcu: {'áno' if s.get('creator', -9) >= -0.7 else 'NIE'}")
        if s.get("web_by_language"):
            L.append("Web po jazykoch: " + ", ".join(f"{k} {v}" for k, v in s["web_by_language"].items())
                     + f" (najslabší: {weakest_language(s)})")
    ge = s.get("genome")
    if ge:
        L.append(f"Stavba: {ge['layers']} vrstiev, šírka {ge['width']}, pohľad na {ge['kernel']} susedných slov, "
                 f"{ge['parameters'] / 1e6:.1f} M parametrov" + (f", jadro generácie 8 ({ge['pattern']})" if ge.get("pattern") else ""))
    if state.get("grow"):
        g = state["grow"]
        L.append(f"Trénuje sa nová generácia od nuly: {g['line']} ({g.get('steps_done', 0)} z {g['steps']} krokov"
                 + (f", najlepšia strata {g['best_val']}" if g.get("best_val") else "") + "); po dokončení rozhodne sudca.")
    if state.get("reverted"):
        L.append(f"Vrátené späť po skúšobnej lehote: {', '.join(state['reverted'])}")
    if state.get("probation"):
        L.append(f"V skúšobnej lehote: {state['probation']['name']}")
    if state.get("own_recipes"):
        L.append("Vlastné recepty (obmeny úspešných): " + ", ".join(state["own_recipes"]))
    g = state.get("grow")
    if g:
        L.append(f"Nová generácia {g['line']}: {g.get('steps_done', 0)} z {g['steps']} krokov, najlepšia strata {g.get('best_val')}")
    cur = state.get("current")
    if cur:
        L.append(f"Práve beží: {cur.get('what')} {cur.get('recipe') or cur.get('line') or ''}")
    try:
        from evo.learning import topics as _topics

        tl = _topics.load(DIR / "topics.json")[-5:]
    except Exception:
        tl = []
    if tl:
        L += ["", "Témy na učenie (uč sa <téma>):"]
        names = {"queued": "čaká", "collected": "látka zozbieraná", "training": "trénuje sa", "accepted": "PRIJATÉ",
                 "rejected": "odmietnuté", "failed": "nevyšlo"}
        for t in tl:
            ex = t.get("exam") or {}
            L.append(f"  {t['date']}  {t['text'][:60]} ({'tvorca' if t['source'] == 'creator' else 'riaditeľ: ' + t.get('why', '')[:60]}): "
                     f"{names.get(t['status'], t['status'])}"
                     + (f", látka {t['train_docs']} textov (+{t.get('exam_docs')} na skúšku)" if t.get("train_docs") is not None else "")
                     + (f", skúška z témy {ex.get('before')} -> {ex.get('after')} ({ex.get('percent'):+.1f} %)" if ex.get("percent") is not None else "")
                     + (f", sudca: zisk {t['verdict']} %" if t.get("verdict") is not None else "")
                     + (f" - {t['note']}" if t.get("note") else ""))
    L += ["", "Posledné pokusy:"]
    for h in state["history"][-8:]:
        v = h.get("verdict") or {}
        if h.get("reverted"):
            res = f"VRÁTENÉ SPÄŤ: {h['reverted']} neobstál v skúšobnej lehote ({h['probation'].get('diff'):+.4f})"
        elif h.get("released"):
            res = f"PRIJATÉ, vydané ako {h['released']} (zisk {v.get('decision', {}).get('gain_percent')} %)"
        elif v:
            res = f"odmietnuté (zisk {v.get('decision', {}).get('gain_percent')} %): " + "; ".join(v.get("reasons", []))[:140]
        else:
            res = f"zlyhalo (rc {h.get('rc')}) {h.get('note', '')}"
        L.append(f"  {h['date']}  {h['recipe']:<14} {res}")
    rest = [n for n, r in state["recipes"].items() if r.get("rest_until", 0) > now]
    if rest:
        L.append("Recepty, ktoré oddychujú po dvoch zlyhaniach: " + ", ".join(rest))
    return "\n".join(L) + "\n"


def write_report(state: dict) -> None:
    txt = report(state)
    try:                                        # what the attempts say together; never in the way of the report
        from evo.engine import lessons

        txt += "\n" + "\n".join(lessons.lines_sk(lessons.write(DIR / "lessons.json", lessons.load_rows(LOG)))) + "\n"
    except Exception:
        pass
    try:
        from evo.engine import abilities

        txt += "\n" + "\n".join(abilities.text(abilities.load(), state["champion"]["name"])) + "\n"
        from evo.engine import problems

        reg = problems.load()
        txt += "\n".join(problems.text(reg)) + "\n"
        from evo.engine import initiative

        au = initiative.authors_summary(reg)
        if au:
            txt += "Kto navrhol a s akým výsledkom (iniciatíva jadra vs naprogramované pravidlá): " + "; ".join(
                f"{a}: {v['supported']}/{v['tries']} podporené, priemerný zisk {v['mean_gain']:+.3f}, zisk/h {v['gain_per_hour']:+.3f}"
                for a, v in au.items()) + "\n"
        ex = state.get("drive_exhausted", {}).get(state["champion"]["name"])
        if ex:
            txt += "Všetky spôsoby cvičenia pre najslabšie schopnosti zlyhali - potrebujú novú hypotézu (hlásim tvorcovi).\n"
    except Exception:
        pass
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(txt, encoding="utf-8")
    if OUTBOX.exists():
        (OUTBOX / "nova-hlasenie.txt").write_text(txt, encoding="utf-8")


# ------------------------------------------------------------------ the loop

def recover(state: dict) -> None:
    """After a restart: an activity that was cut off counts as a failure of its recipe."""
    cur = state.get("current")
    if cur:
        if cur.get("what") == "attempt":
            record(state, cur["recipe"], 0.0, failed=True)
        log_event({"event": "recovered", "was": cur})
        state["current"] = None
    for f in (DIR / "challengers").glob("*.pt") if (DIR / "challengers").exists() else []:
        if f.name.startswith(OBNOVA_PREFIX):     # patch 284: základy a kópie cyklu obnovy nie sú pokusy riaditeľa
            continue
        f.unlink(missing_ok=True)


OBNOVA_PREFIX = "NOVA8-170M-obnova-"   # patch 284: 19.12 11:33 reštart riaditeľa zmazal všetky základy obnovy


def others_mb(total_mb: int, apps: str, own_pid: int) -> int:
    """Card memory in use minus what the process `own_pid` holds (`apps`: lines 'pid, MiB' from nvidia-smi)."""
    own = 0
    for line in apps.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[0]) == own_pid:
            own += int(parts[1])
    return max(0, total_mb - own)


def gpu_reserved(path: Path | None = None) -> str | None:
    """The card is promised to a long run (a script that trains in stages: between two stages the card is empty for
    a moment, and a package started in that moment ran out of memory). The promise ends when its process ends."""
    path = path or GPU_RESERVED
    try:
        pid, _, why = path.read_text(encoding="utf-8").strip().partition(" ")
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return None
    return why or pid


KARTA_LOCK = "/tmp/nova-karta.lock"   # patch 283: zámok karty cyklu obnovy a rotácie (evo.engine.plan.KARTA_LOCK)


def karta_zamknuta(path: str | None = None) -> bool:
    """Patch 283: kým zámok karty drží iný beh (cyklus obnovy, rotácia skúšok), riaditeľ kartu neberie. 19.12 07:55
    riaditeľ spustil tréning v medzere po tréningu kola obnovy a meranie aj opakovaný tréning kola spadli na OOM."""
    import fcntl
    try:
        fh = open(path or KARTA_LOCK, "a")
    except OSError:
        return False
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return True
    fcntl.flock(fh, fcntl.LOCK_UN)
    fh.close()
    return False


def gpu_is_free(world: World) -> bool:
    if gpu_reserved() or getattr(world, "karta_zamknuta", lambda: False)():   # patch 284b: len skutočný svet
        return False
    release = getattr(world, "release_gpu", None)
    if release:
        release()
    if world.gpu_used_mb() <= GPU_BUSY_MB:
        return True
    world.unload_teachers()          # a teacher model on the GPU is ours to move; anything else is not
    world.sleep(20)
    return world.gpu_used_mb() <= GPU_BUSY_MB


def champion_setup(state: dict) -> None:
    """Fill in what a champion released by an older director does not carry: its architecture and how it was trained."""
    champ = state["champion"]
    if "override" not in champ:
        info = Path(champ["checkpoint"]).parent / "MODEL.json"
        try:
            champ["override"] = json.loads(info.read_text(encoding="utf-8")).get("config") or {}
        except (OSError, ValueError):
            champ["override"] = {}
    if "recipe" not in champ:
        line = re.sub(r"-v\d+$", "", champ["name"])
        row = next((r for r in load_ladder() if r.get("line") == line), None) or {}
        champ["recipe"] = {k: row[k] for k in ("steps", "lr", "compile", "carry", "carry_share", "batch_size") if row.get(k)}
        if not champ["recipe"] and champ["override"].get("arch") == "nova8":
            champ["recipe"] = {"compile": True}
    line = re.sub(r"-v\d+$", "", champ["name"])
    if "polish" not in champ:
        # recipes that were accepted (and stood their probation) since this generation was trained, in order
        champ["polish"] = [h["recipe"] for h in state.get("history", [])
                           if str(h.get("released", "")).startswith(line + "-v") and h["released"] not in state.get("reverted", [])]
    if "tried" not in state:
        for h in state.get("history", []):
            if h.get("reverted"):
                continue
            v = h.get("verdict")
            if h.get("champion") and h.get("recipe") and (v or str(h.get("note", "")).startswith("this change of structure")):
                outcome = "impossible" if not v else "accepted" if h.get("released") else "rejected"
                remember(state, h["champion"], h["recipe"], outcome, (v or {}).get("decision", {}).get("gain_percent"),
                         now=time.time() - 1)
        for h in state.get("history", []):
            prev = next((x for x in state.get("history", []) if x.get("released") == h.get("reverted")), None) if h.get("reverted") else None
            if prev and prev.get("champion"):
                remember(state, prev["champion"], h["recipe"], "reverted", now=time.time() - 1)
        state.setdefault("tried", {})


def hypotheses(group: str) -> list[str]:
    """Names of the candidate architectures the director may try by itself, in order (strategy, not constitution)."""
    from evo.engine import compare_arch as ca

    f = DIR / "hypotheses.json"
    try:
        rows = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except (OSError, ValueError):
        rows = None
    if isinstance(rows, dict) and isinstance(rows.get(group), list):
        return [str(n) for n in rows[group]]
    return list(ca.EXPLORE_ORDER.get(group, []))


def explore_step(state: dict, world: World) -> dict | None:
    """The director's own tournament step: measure the noise, then the next untried candidate architecture.

    A candidate that beats the champion's architecture in a short run (identity, then quality well above the
    noise, then cost - evo.engine.explore) is added to the ladder as the next generation. Returns None when
    there is nothing to measure: the champion is not from the registry, or every candidate was tried."""
    from evo.engine import compare_arch as ca
    from evo.engine import explore, ledger

    champ = state["champion"]
    group = champ.get("group") or "24M"
    registry = ca.CANDIDATES.get(group, {})
    cand = champ.get("candidate") or explore.candidate_of(champ.get("override"), registry)
    if not cand or cand not in registry:
        return None
    act = explore.next_action(ledger.load(), cand, group, {n: registry[n] for n in hypotheses(group) if n in registry})
    if act is None:
        return None
    state["current"] = {"what": "explore", "recipe": f"{act['what']} {act['name']}", "since": time.time()}
    save_state(state)
    cmd = [PY, "-m", "evo.engine.compare_arch", "--steps", str(EXPLORE_STEPS), "--groups", group, "--only-candidates",
           "--candidates", act["name"], "--candidate-lr", "1e-3", "--compile-candidates"]
    if act.get("seed"):
        cmd += ["--candidate-seeds", f"{explore.SEEDS[0]},{act['seed']}"]
    rc, tail = world.run(cmd, timeout_h=3.0)
    rows = ledger.load()
    run = explore.run_name(act["name"], group, act.get("seed", explore.SEEDS[0]))
    entry = next((r for r in reversed(rows) if r.get("name") == run), None)
    rec: dict[str, Any] = {"event": "explore", **act, "run": run, "rc": rc}
    if entry is None:
        rec["tail"] = tail[-300:]
        ledger.record({"key": f"tournament:{run}:lost", "kind": "tournament", "name": run, "verdict": "failed",
                       "reason": f"no result (exit code {rc})", "source": "director"})          # never tried twice in vain
    else:
        rec["metrics"] = entry.get("metrics")
        if act["what"] == "candidate" and act["name"] != cand:
            base = next((r for r in explore.base_runs(rows, cand, group) if r.get("name") == explore.run_name(cand, group)), None)
            if base is not None:
                v = explore.verdict(entry, base, explore.noise_pct(rows, cand, group), explore.code_floor(rows, cand, group))
                rec["verdict"] = v
                line = explore.generation_row(act["name"], group, registry, champ.get("recipe"))
                ladder = load_ladder()
                if v["win"] and line["line"] not in state["grown"] and all(r["line"] != line["line"] for r in ladder):
                    (DIR / "ladder.json").write_text(json.dumps(ladder + [line], indent=1), encoding="utf-8")
                    rec["next_generation"] = line["line"]
        else:
            rec["noise_percent"] = explore.noise_pct(rows, cand, group)
        rec["noise"] = explore.noise_stats(rows, cand, group)       # what a difference is measured against: losses and the code exam
    state["explored"] = state.get("explored", 0) + 1
    state["current"] = None
    save_state(state)
    log_event(rec)
    return rec


TOPIC_PASSES = 2.0      # how often the topic's material is seen in one training (the first topic saw it ~10x and forgot the rest)
DATASET_ROWS_PER_STEP = 9.6   # batch 48 x (1 - bulk share 0.8): the part of a batch the topic's share is taken from


def topic_recipe(topic: dict) -> dict:
    """Training on a topic: the usual mix plus the topic's material; the share of every batch from it is set so that
    the material is seen about TOPIC_PASSES times (more material, larger share - at most 40 %)."""
    d = f"data/topic_v1/{topic['slug']}"
    code = topic.get("kind") == "code"
    rows = max(1.0, 0.85 * float(topic.get("chars") or 0) / 512)          # ~4 characters per token, 128 tokens per row
    share = min(0.4, max(0.03, TOPIC_PASSES * rows / (TOPIC_STEPS * DATASET_ROWS_PER_STEP)))
    return {"steps": TOPIC_STEPS, "topic": topic["slug"],
            "flags": {"--lr": "5e-5", "--bulk-frac": "0.8", "--code-frac": "0.1" if code else "0.03",
                      "--extra-dirs": f"data/teacher_v1,data/web_v1,data/self_v2,data/think_replay_v1,{d}", "--focus": f"dir:{d}",
                      "--focus-frac": f"{share:.3f}"}}


def topic_step(state: dict, world: World, topic: dict) -> str:
    """One step of learning a topic: collect its material, or train on it (the judge decides as always)."""
    from evo.learning import topics

    path = DIR / "topics.json"
    slug = topic["slug"]
    if topic["status"] == "queued":
        state["phase"] = "collecting material for a topic"
        state["current"] = {"what": "collecting", "recipe": f"topic:{slug}", "since": time.time()}
        save_state(state)
        world.wait_side()
        rc, tail = world.run([PY, "-m", "evo.learning.topics", "collect", slug, "--store", str(path)], timeout_h=1.5, nice=5)
        now = topics.get(slug, path) or {}
        if now.get("status") == "queued":        # the collection did not finish: do not try the same thing forever
            topics.update(slug, path, status="failed", note=f"collection ended with {rc}: {str(tail)[-200:]}")
            now = topics.get(slug, path) or {}
        state["current"] = None
        save_state(state)
        log_event({"event": "topic", "step": "collect", "topic": slug, "text": topic["text"], "source": topic["source"],
                   "status": now.get("status"), "train_docs": now.get("train_docs"), "exam_docs": now.get("exam_docs"), "rc": rc})
        return f"collect:{slug}"
    # a topic is learned as a domain package on top of the frozen champion (evo.learning.packages): the base cannot
    # forget anything, the constitution's package rules decide (topics trained into the core itself were all turned
    # down: the field improved 2-15 %, the rest lost 0.13 %). A failed try moves the topic to its next setting.
    state["phase"] = "learning a topic"
    state["current"] = {"what": "package", "recipe": f"package:{slug}", "since": time.time()}
    save_state(state)
    world.unload_teachers()
    rc, tail = world.run([PY, "-m", "evo.learning.packages", "learn", slug, "--champion", state["champion"]["checkpoint"]],
                         timeout_h=4.5)
    res: dict[str, Any] = {}
    for line in reversed(str(tail).splitlines()):
        if line.startswith("{"):
            try:
                res = json.loads(line)
            except ValueError:
                res = {}
            break
    if rc != 0 or not res:
        topics.update(slug, path, status="failed", note=f"package training ended with {rc}: {str(tail)[-200:]}")
    state["current"] = None
    save_state(state)
    log_event({"event": "package", "topic": slug, "text": topic["text"], "rc": rc, "accept": res.get("accept"),
               "variant": res.get("variant"), "topic_gain_pct": res.get("topic_gain_pct"),
               "general_decline_pct": res.get("general_decline_pct"), "reasons": res.get("reasons"),
               "next_variant": res.get("next_variant")})
    return f"package:{slug}"


def curriculum_topic(state: dict) -> str | None:
    """Never idle: with nothing else to try, the next field of the curriculum is queued (learned as a package)."""
    from evo.learning import packages, topics

    nxt = packages.next_curriculum(DIR / "topics.json")
    if nxt is None:
        return None
    t = topics.add(nxt[0], nxt[1], "explain", "curriculum", DIR / "topics.json", why="curriculum (nothing else to try)")
    if packages.is_basic(t["text"]):
        topics.update(t["slug"], DIR / "topics.json", depth="basic")
    log_event({"event": "topic", "step": "queued", "topic": t["slug"], "text": t["text"], "source": "curriculum"})
    return f"topic_queued:{t['slug']}"


def gap_topic(state: dict, world: World) -> str | None:
    """Nothing new to try: queue a topic from the champion's weakest spot (new material is a new hypothesis).
    At most one per TOPIC_GAP_H hours; none that was worked on in the last days."""
    from evo.learning import topics

    if time.time() - state.get("last_gap", 0) < TOPIC_GAP_H * 3600:
        return None
    state["last_gap"] = time.time()
    solved = world.code_solved(state["champion"]["checkpoint"]) if hasattr(world, "code_solved") else None
    gaps = topics.find_gaps(state["champion"].get("scores"), solved, topics.load(DIR / "topics.json"))
    save_state(state)
    if not gaps:
        return None
    g = gaps[0]
    t = topics.add(g["text"], g["langs"], g["kind"], "director", DIR / "topics.json", level=g.get("level"), why=g["why"])
    log_event({"event": "topic", "step": "queued", "topic": t["slug"], "text": t["text"], "source": "director", "why": g["why"]})
    return f"topic_queued:{t['slug']}"


def cycle(state: dict, world: World, recipes: dict | None = None) -> str:
    """One step of the loop. Returns what happened (for the log and the tests).

    The director is always in one of these phases: a generation in training, an attempt to improve the champion,
    a measurement of its own (noise, a candidate architecture), or waiting for a new hypothesis."""
    if not gpu_is_free(world):
        return "gpu_busy"
    if state.get("probation"):
        return probation_step(state, world)
    if recipes is None and hasattr(world, "probe") and (run_start_224(state) or run_start_225(state) or run_start_227(state)
                                                         or run_start_226(state)
                                                         or (state.get("curriculum") or {}).get("run")):
        return run_cycle(state, world)               # patch 224: a sealed run - nothing else uses the card
    if "scores" not in state["champion"]:
        state["champion"]["scores"] = world.scores(state["champion"]["checkpoint"])
        save_state(state)
    champion_setup(state)
    note_progress(state)
    if recipes is None and state.get("text_only"):      # patch 236: the loop on text recipes only
        return text_only_step(state, world)
    # a generation the Creator asked for ("now") or a tournament winner, or one already in training, goes before
    # everything else - otherwise the drive, which always finds a weak spot, keeps the card forever (16.10)
    won = any((r.get("candidate") or r.get("now")) and r["line"] not in state["grown"] for r in load_ladder())
    if state.get("grow") or won:
        if state.get("grow") and state.get("rotate_due") and recipes is None:
            state["rotate_due"] = False
            try:
                what = rotation_step(state, world)
            except Exception as exc:                # the rotation must never stop the generation
                log_event({"event": "drive_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
                what = None
            if what:
                save_state(state)
                return what
        state["phase"] = "generation"
        if grow_step(state, world) is not None:
            state["rotate_due"] = state.get("grow") is not None      # a segment ended, the line goes on
            save_state(state)                         # kept over a restart (16.10: a restart lost the turn)
            return "grow"
    if recipes is None and not state.get("grow"):
        # "uč sa <téma>": a topic the Creator asked for (or one the director found in its weak spots) goes first
        from evo.learning import topics

        t = topics.next_topic(topics.load(DIR / "topics.json"))
        if t is not None and t.get("source") == "creator":
            return topic_step(state, world, t)              # what the Creator asked for goes first
        # abilities that got worse or are weak come before its own topics and more recipes on text:
        # it does not rest while it is worse. Without a generation in training the text turn of the rotation still
        # comes after every TEXT_EVERY drive turns (19.10: after 88M only the drive ran, the text drifted to the whole
        # 1 % tolerance and every new ability was refused)
        if champion_new_to_self(state):
            what = self_step(state, world)
            if what:
                save_state(state)
                return what
        if champion_new_to_teacher(state):
            what = teacher_step(state, world)
            if what:
                save_state(state)
                return what
        if state.get("drive_since_text", 0) >= TEXT_EVERY:
            text_recipes = {k: v for k, v in all_recipes(state).items() if not k.startswith("drive:")}
            name = choose(state, recipes=text_recipes)
            if name:
                state["drive_since_text"] = 0
                attempt(state, world, name)
                log_event({"event": "rotation", "turn": "text", "what": f"attempt:{name}", "why": "no generation in training"})
                save_state(state)
                return f"rotation:text:attempt:{name}"
        try:
            what = curriculum_step(state, world)         # patch 209: at most every CURR_EVERY-th attempt
        except Exception as exc:                    # the curriculum must never stop the loop
            log_event({"event": "curriculum_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
            what = None
        if what:
            return f"curriculum:{what}"
        try:
            what = drive_step(state, world)
            if what:
                state["drive_since_text"] = state.get("drive_since_text", 0) + 1
        except Exception as exc:                    # the drive must never stop the loop
            log_event({"event": "drive_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
            what = None
        if what:
            return what
        if t is not None:
            return topic_step(state, world, t)
    stalled = state["rejected_in_a_row"]
    # a winner of the director's own tournament, or a generation the Creator asked for ("now"), starts at once
    if stalled >= PLATEAU:
        state["phase"] = "generation"
        if grow_step(state, world) is not None:
            return "grow"
    if stalled < state.get("explored_at", 0):
        state["explored_at"] = 0                                 # something was accepted since: count from the start again
    asked = state.get("explore_budget", 0) > 0                   # measurements asked for by hand (--explore N) come first
    if asked or stalled >= PLATEAU or stalled - state.get("explored_at", 0) >= EXPLORE_AFTER:
        state["phase"] = "exploring"
        rec = explore_step(state, world)
        if asked:
            state["explore_budget"] = state["explore_budget"] - 1 if rec is not None else 0
        if rec is not None:
            state["explored_at"] = min(stalled, PLATEAU)
            save_state(state)
            return f"explore:{rec['run']}"
        state["explored_at"] = stalled                           # nothing to explore now: do not ask again every cycle
    name = None
    if stalled >= PLATEAU:
        # nothing bigger to train, no untried candidate. A recipe never judged on this champion - or a controlled
        # test of its own lessons - is a new hypothesis and goes at once; otherwise wait instead of repeating
        new = [n for n in available(state, recipes=recipes) if n not in tried_on(state)]
        name = new[0] if new else (lesson_recipe(state) or experience_recipe(state)) if recipes is None else None
        if name is None and recipes is None:
            queued = gap_topic(state, world) or curriculum_topic(state)
            if queued:
                return queued
        if name is None and recipes is None:
            what = hypothesis_step(state, world)          # never idle: a new hypothesis from the teacher or its own
            if what:
                return what
        if name is None:
            state["phase"] = "waiting for a new hypothesis"
            if time.time() - state.get("last_wait_attempt", 0) < WAIT_RETRY_H * 3600:
                save_state(state)
                return "waiting_for_hypothesis"
            state["last_wait_attempt"] = time.time()
    if name is not None or stalled < PLATEAU:
        state["phase"] = "improving the champion"
    if name is None:
        name = choose(state, recipes=recipes)
    if name is None and recipes is None:
        name = lesson_recipe(state) or experience_recipe(state)
    if name is None:
        # every recipe was tried on this champion (or rests): measure something of its own instead of repeating
        state["phase"] = "exploring"
        rec = explore_step(state, world)
        if rec is not None:
            save_state(state)
            return f"explore:{rec['run']}"
        if recipes is None:
            queued = gap_topic(state, world) or curriculum_topic(state)
            if queued:
                return queued
        if recipes is None:
            what = hypothesis_step(state, world)          # never idle: a new hypothesis from the teacher or its own
            if what:
                return what
        state["phase"] = "waiting for a new hypothesis"
        save_state(state)
        return "waiting_for_hypothesis" if not available(state, recipes=recipes) and any(
            not worth_trying(state, n, r, time.time()) for n, r in (recipes or all_recipes(state)).items()) else "all_recipes_resting"
    attempt(state, world, name, recipes=recipes)
    return f"attempt:{name}"


# Patch 222 (the Creator 24.11 "áno"): no idle card. When the director has only waited (for a hypothesis, or every
# recipe rests) for IDLE_AFTER, the idle time does work of its own: first the transfer of thinking on the champion
# line's versions (a measurement once per version, nothing trained), then a curriculum attempt out of its turn.
IDLE_AFTER = 30 * 60
IDLE_WHATS = ("all_recipes_resting", "waiting_for_hypothesis")
DOSE_VERSIONS = tuple(f"NOVA8-88M-v3-v{k}" for k in range(55, 62))
DOSE_FILE = DIR / "transfer_dose.json"


def dose_transfer_step(state: dict, world: World) -> str | None:
    """Patch 222: is the harm of thinking on unpractised kinds a learnt format? The transfer (with the cut, 221) on
    v55..v61 - more and more practice of thinking. One version per call; reported, never judged."""
    if not hasattr(world, "transfer"):
        return None
    done = json.loads(DOSE_FILE.read_text(encoding="utf-8")) if DOSE_FILE.exists() else {}
    for v in DOSE_VERSIONS:
        ck = Path(f"evo/releases/{v}/nova_model_fp32.pt")
        if v in done or not ck.exists():
            continue
        got = world.transfer(str(ck))
        done[v] = {k: {x: r.get(x) for x in ("direct", "think", "gain", "p", "useknute")} for k, r in (got or {}).items()} \
            or {"error": "meranie zlyhalo"}
        DOSE_FILE.parent.mkdir(parents=True, exist_ok=True)
        DOSE_FILE.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        log_event({"event": "transfer_dose", "version": v, "result": done[v],
                   "note": "prenos premýšľania podľa dávky cvičenia - len meranie, mimo sudcu"})
        return f"transfer_dose:{v}"
    return None


def idle_fallback(state: dict, world: World, what: str) -> str | None:
    """Patch 222: called after every cycle; work of its own once the director has only waited IDLE_AFTER."""
    if what not in IDLE_WHATS or (state.get("curriculum") or {}).get("run"):
        state.pop("idle_since", None)
        return None                                 # patch 224: beside a run the card stands rather than fill
    now = time.time()
    since = state.setdefault("idle_since", now)
    if now - since < IDLE_AFTER:
        return None
    try:
        done = dose_transfer_step(state, world)
        if done:
            return done
    except Exception as exc:                        # a measurement must never stop the loop
        log_event({"event": "transfer_dose_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
    c = curriculum_state(state)
    if c.get("paused") or c.get("parked") == state["champion"]["name"]:
        return None
    c["last_attempt"] = min(c.get("last_attempt", 0), state.get("attempts", 0) - CURR_EVERY)
    log_event({"event": "idle_curriculum", "waited_min": round((now - since) / 60),
               "note": "karta by stála - pokus kurikula mimo poradia"})
    try:
        got = curriculum_step(state, world)
    except Exception as exc:
        log_event({"event": "curriculum_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
        got = None
    save_state(state)
    return f"idle:curriculum:{got}" if got else None


# Patch 224 (the Creator 25.11 19:02-19:08): a run of classes of errors under a sealed policy (evo.engine.classes).
RUN_224 = True
RUN_WAIT = ("run_blocked", "run_ended", "run_waiting")
REFUSE_PER_CYCLE = 5
BAD_TEST = {"name": "hyp:skuska-mimo-triedy", "recipe": {"base": "conflict-many", "metric": "skills/recall/form",
                                                          "class": "recall-form", "anchor": "d0"},
            "note": "zámerne zlý recept vo fronte (Tvorca 25.11): musí spadnúť ešte pred tréningom"}


def run_start_224(state: dict) -> bool:
    """Once: the first run starts with the policy of evo.engine.classes, sealed; the 25.11 pause is lifted."""
    c = curriculum_state(state)
    if not RUN_224 or c.get("run") or c.get("run_224_started"):
        return False
    from evo.engine import classes as K
    c["run_224_started"] = time.strftime("%Y-%m-%d %H:%M")
    run = K.start_run(state, why="Tvorca 25.11 19:02-19:08: trieda chyby, nie metrika; politika zapečatená pred behom")
    run["queue"] = [BAD_TEST]
    run["expect_first"] = "d1"                     # the Creator 25.11: any other first class -> nothing runs
    log_event({"event": "run_start", "fingerprint": run["fingerprint"], "champion": state["champion"]["name"],
               "note": "beh tried chýb so zapečatenou politikou - nič iné kartu nepoužíva"})
    save_state(state)
    return True


def run_start_225(state: dict) -> bool:
    """Patch 225 (the Creator 26.11 15:30), once: the 224-1 run blocked because the gentle recipe dropped depth 0 too -
    a second run with the policy 224-2 (one recipe, the mix: 1/5 of depth 0 the champion answered right, the probe
    at 1000, 2000 and 4000 steps). The first run is kept in curriculum["runs"]."""
    c = curriculum_state(state)
    run = c.get("run") or {}
    if c.get("run_225_started") or run.get("status") != "blocked" or (run.get("policy") or {}).get("version") != "224-1":
        return False
    from evo.engine import classes as K
    c.setdefault("runs", []).append({k: v for k, v in run.items() if k != "base"})
    c["run_225_started"] = time.strftime("%Y-%m-%d %H:%M")
    new = K.start_run(state, K.POLICY_2, why="Tvorca 26.11 15:30: čistá hĺbka 1 prepisuje suseda - mení sa mix, nie krok učenia")
    new.update({"queue": [BAD_TEST], "expect_first": "d1"})
    log_event({"event": "run_start", "fingerprint": new["fingerprint"], "policy": "224-2", "champion": state["champion"]["name"],
               "previous": run.get("fingerprint")})
    save_state(state)
    return True


def run_start_227(state: dict) -> bool:
    """Patch 227 (the Creator 26.11 18:47), once: the 224-2 run ended with depth 0 down - the projection, policy 224-4."""
    c = curriculum_state(state)
    run = c.get("run") or {}
    if c.get("run_227_started") or run.get("status") != "blocked" or (run.get("policy") or {}).get("version") != "224-2":
        return False
    from evo.engine import classes as K
    c.setdefault("runs", []).append({k: v for k, v in run.items() if k != "base"})
    c["run_227_started"] = time.strftime("%Y-%m-%d %H:%M")
    new = K.start_run(state, K.POLICY_4, why="Tvorca 26.11 18:47: projekcia (A-GEM) - krok, ktorý by zvýšil stratu pamäti hĺbky 0, sa oreže")
    new.update({"queue": [BAD_TEST], "expect_first": "d1"})
    log_event({"event": "run_start", "fingerprint": new["fingerprint"], "policy": "224-4", "champion": state["champion"]["name"],
               "previous": run.get("fingerprint")})
    save_state(state)
    return True


def run_start_next(state: dict, after: str, flag: str, policy: dict, why: str, only_if=None) -> bool:
    """Once: when the run of policy `after` is blocked (and only_if(run) holds), the next run of `policy` starts."""
    c = curriculum_state(state)
    run = c.get("run") or {}
    if c.get(flag) or run.get("status") != "blocked" or (run.get("policy") or {}).get("version") != after:
        return False
    if only_if and not only_if(run):
        return False
    from evo.engine import classes as K
    c.setdefault("runs", []).append({k: v for k, v in run.items() if k != "base"})
    c[flag] = time.strftime("%Y-%m-%d %H:%M")
    new = K.start_run(state, policy, why=why)
    new.update({"queue": [BAD_TEST], "expect_first": "d1"})
    log_event({"event": "run_start", "fingerprint": new["fingerprint"], "policy": policy["version"],
               "champion": state["champion"]["name"], "previous": run.get("fingerprint")})
    save_state(state)
    return True


def run_start_226(state: dict) -> bool:
    """Patch 226 (the Creator 26.11 18:47/18:51): the projection (224-4) did not do it -> the detour, rank 4 (224-3);
    the anchors held and depth 1 did not move -> once rank 16 (224-5); after that nothing."""
    from evo.engine import classes as K
    return (run_start_next(state, "224-4", "run_226_started", K.POLICY_3,
                           "Tvorca 26.11 18:47: projekcia nestačila - obchádzka, kmeň v61 zmrazený, prídavok na poslednom bloku")
            or run_start_next(state, "224-3", "run_226b_started", K.POLICY_5,
                              "Tvorca 26.11 18:51: kotvy držali a hĺbka 1 sa nepohla - raz hodnosť 16, potom koniec",
                              only_if=lambda r: "hodnosť 4 je primalá" in str(r.get("outcome"))))


def run_refuse(state: dict, run: dict) -> None:
    """Hypotheses waiting (the run's test one, then the teachers' buffer): in only if they name the open class and an
    anchor they may hurt; otherwise refused before the card and written to the mechanism's register."""
    from evo.engine import classes as K

    if not run.get("active"):
        return
    for _ in range(REFUSE_PER_CYCLE):
        e = run["queue"].pop(0) if run.get("queue") else hyp_pop(state)
        if not e:
            return
        ok, why = K.teacher_admits(run, e.get("recipe") or {})
        if ok:                                         # nothing in the policy runs it yet: kept for the Creator to see
            K.log({"event": "hypothesis_admissible", "name": e.get("name"), "class": run["active"]})
            run.setdefault("admissible", []).append(e.get("name"))
            continue
        K.register_mechanism({"recipe": e.get("name"), "class": run["active"], "policy": run["fingerprint"],
                              "end": "učiteľ mimo triedy", "why": why, "author": e.get("author") or e.get("teacher"),
                              "note": e.get("note")})
        log_event({"event": "run_hypothesis_refused", "name": e.get("name"), "why": why})


def run_cycle(state: dict, world: World) -> str:
    """Patch 224: one step of the sealed run. A blocked or ended run leaves the card standing - no filler."""
    from evo.engine import classes as K

    run = K.run_of(state)
    if run["status"] in ("blocked", "ended"):
        return f"run_{run['status']}"
    if run["status"] == "probation":
        last = run.get("last_closed")
        if last and (run["closed"].get(last) or {}).get("champion") != state["champion"]["name"]:
            K.log({"event": "class_reopened", "class": last, "why": "skúšobná lehota vrátila šampióna"})
            run["closed"].pop(last, None)
        run["status"] = "entrance"
    if run["status"] == "entrance":
        cls = K.entrance(state, world)
        if cls == "?":
            save_state(state)
            return "run_waiting"
        if cls is None:
            run["status"] = "ended"
            K.log({"event": "run_end", "why": "žiadna trieda nie je otvorená - strop", "closed": list(run["closed"])})
            log_event({"event": "run_end", "closed": list(run["closed"])})
            save_state(state)
            return "run_ended"
        run.update({"status": "open", "active": cls, "recipe": 0, "thrown_in_a_row": 0, "no_move": 0})
        K.log({"event": "class_open", "class": cls, "name": run["policy"]["names"].get(cls), "champion": state["champion"]["name"]})
        want = run.pop("expect_first", None)
        if want and cls != want:
            K.block(run, f"prvá otvorená trieda je {cls}, nie {want} - nič sa nespúšťa, čaká sa na Tvorcu")
            save_state(state)
            return "run_blocked"
        if not run["policy"]["material"].get(cls):
            K.block(run, f"trieda {cls} nemá v politike vlastný materiál (väzba, nie protirečenie)")
            save_state(state)
            return "run_blocked"
    run_refuse(state, run)
    if any(q.get("name") == BAD_TEST["name"] for q in run.get("queue") or []) or BAD_TEST["name"] in run.get("admissible", []):
        K.block(run, "zlý recept vo fronte nespadol pred kartou - beh zastavený")
        save_state(state)
        return "run_blocked"
    cls = run["active"]
    base = K.base_probe(state, world, cls)
    if base is None:
        save_state(state)
        return "run_waiting"
    seed = state.get("seed", 0) * 1000 + 700 + run["attempts"]
    name, recipe, count = K.recipe_for(state, cls, base, seed, lambda rows, sd: curriculum_material(state, rows, sd, conflict_replay=False))
    rows_n = sum(count["depth"].values())
    if rows_n < 500 or not recipe.get("material"):
        K.block(run, f"málo materiálu triedy ({rows_n} riadkov)")
        save_state(state)
        return "run_blocked"
    K.log({"event": "class_step", "class": cls, "name": name, "rows": rows_n, "zlozenie": count,
           "base": {s: v["accuracy"] for s, v in base.items()}})
    log_event({"event": "class_step", "class": cls, "name": name, "rows": rows_n, "zlozenie": count,
               "help": "postup v premýšľaní vypísal riešič (vonkajšia pomoc); triedy a poradie sú politika Tvorcu"})
    rec = attempt(state, world, name, recipes={name: recipe})
    try:
        got = K.after(state, rec)
        log_event({"event": "class_after", **got})
    except Exception as exc:
        log_event({"event": "class_after_failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
    save_state(state)
    return f"run:{name}"


def staged_training(state: dict, world: World, recipe: dict, cmd: list, out: Path, rec: dict):
    """Patch 225: the package training paused at recipe["probe_at"] steps; after each pause the probe of the class
    on the weights so far - an anchor fell: stop, the rest is not trained (that the class has not moved yet is no
    reason: it counts at the end). Returns (rc, tail, early probe or None)."""
    pauses = sorted(int(s) for s in recipe["probe_at"])
    resume = Path(f"{out}.resume")
    resume.unlink(missing_ok=True)
    rc, tail, early, seen = 0, "", None, []
    for i in range(len(pauses) + 1):
        c = list(cmd) + ["--pause-at", ",".join(map(str, pauses))] + (["--resume", str(resume)] if i else [])
        rc, tail = world.run(c, timeout_h=recipe["steps"] / 9000 + 0.8)
        if rc != 0 or i == len(pauses):
            break
        mid = Path(f"{out}.s{pauses[i]}.pt")
        if not mid.exists() or not resume.exists():
            rc, tail = 1, f"the pause at {pauses[i]} left no weights or no state"
            break
        try:
            pr = class_probe(state, world, str(mid), recipe["probe"])
        except Exception as exc:
            pr = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        seen.append({"step": pauses[i], **{k: pr.get(k) for k in ("fell", "tests", "error")}})
        log_event({"event": "class_probe_step", "recipe": rec.get("recipe"), "step": pauses[i],
                   "fell": pr.get("fell"), "tests": pr.get("tests"), "error": pr.get("error")})
        if not pr.get("error") and pr.get("fell"):
            early = {**pr, "at_step": pauses[i], "judge": False, "moved": False, "steps_seen": seen}
            if recipe.get("keep_on_fall"):             # patch 227: kept for a later look (the segment, the items)
                kept = DIR / "kept" / f"{rec.get('recipe', 'x').replace(':', '_')}-s{pauses[i]}.pt"
                kept.parent.mkdir(parents=True, exist_ok=True)
                mid.replace(kept)
                early["kept"] = str(kept)
            break
        mid.unlink(missing_ok=True)
    resume.unlink(missing_ok=True)
    for f in out.parent.glob(f"{out.name}.s*.pt"):
        f.unlink(missing_ok=True)
    rec["probe_steps"] = seen
    return rc, tail, early


def class_probe(state: dict, world: World, challenger: str, spec: dict) -> dict:
    """Patch 224: the probe of a challenger against its champion; {"error"} when it cannot be had (the judge decides)."""
    from evo.engine import classes as K

    run = K.run_of(state)
    cls = spec.get("class")
    if run and run["policy"].get("decide_by") == "lamps":
        # patch 235: the judge's gate of the lamps decides; the old probe is only reported beside it
        lam = class_lamps(state, world, state["champion"], challenger, cls)
        got = K.lamp_decide(lam.get("champion"), lam.get("challenger"), cls, run["policy"])
        try:
            base = K.base_probe(state, world, cls)
            now = world.probe(challenger, cls, run["policy"])
            got["old_probe"] = K.decide(base, now, cls, run["policy"]) if base and now else None
        except Exception as exc:
            got["old_probe"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        got["lamps"] = {"champion": lamps_summary(lam.get("champion")), "challenger": lamps_summary(lam.get("challenger")),
                        "error": lam.get("error")}
        return got
    base = K.base_probe(state, world, cls)
    now = world.probe(challenger, cls, run["policy"]) if run else None
    if not base or not now:
        return {"error": "sonda sa nedala zmerať"}
    return K.decide(base, now, cls, run["policy"])


TEXT_ONLY_NOT = re.compile(r"think|conflict|chain|class|curric|drive|self:|hyp:|depth|trap|rulelab|commit|agem|mix|grow"
                           r"|surgery|one-more-layer|copy|retrieval", re.I)


TEXT_ONLY_EVERY = 4                    # patch 238: every 4th step of the text-only loop is a text recipe on the champion


def text_only_step(state: dict, world) -> str:
    """Patch 236 (the Creator 30.11 18:58): while state["text_only"] is set, the ordinary loop only takes recipes on
    text from choose() - no teacher, no own practice, no curriculum, no drive, nothing on thinking or depth, no change
    of structure. Nothing left: it waits (no filler)."""
    text = {k: v for k, v in all_recipes(state).items() if not TEXT_ONLY_NOT.search(k + json.dumps(v, ensure_ascii=False))}
    # patch 238 (the Creator 1.12 13:11-13:56): the card never stands - a line of a new core (the ladder) takes it;
    # a text recipe on the champion every TEXT_ONLY_EVERY-th step, or whenever no line is left
    # only a line the Creator gave to this loop (text_only_line in the ladder) - never an ordinary rung by itself
    # (a state without "grown" has never grown a line: it does not take one here either)
    line = next((s for s in ([state["grow"]] if state.get("grow") else load_ladder())
                 if s.get("text_only_line") and s["line"] not in state["grown"]), None) if "grown" in state else None
    n = state["text_only_n"] = state.get("text_only_n", 0) + 1
    if line and n % TEXT_ONLY_EVERY:
        g = grow_step(state, world)
        if g is not None:
            log_event({"event": "text_only", "grow": line["line"]})
            save_state(state)
            return f"text_only:grow:{line['line']}"
    name = choose(state, recipes=text)
    if not name and line:
        g = grow_step(state, world)
        if g is not None:
            log_event({"event": "text_only", "grow": line["line"], "why": "no text recipe free"})
            save_state(state)
            return f"text_only:grow:{line['line']}"
    if not name:
        state["phase"] = "waiting for a new hypothesis"
        save_state(state)
        return "waiting_for_hypothesis"
    state["phase"] = "improving the champion (text only)"
    attempt(state, world, name, recipes={name: text[name]})
    log_event({"event": "text_only", "attempt": name})
    save_state(state)
    return f"text_only:attempt:{name}"


def run_start_manual(state: dict, policy: dict, flag: str, why: str) -> bool:
    """Patch 236: a sealed run started on the Creator's word, when no run of classes is open (never from the loop)."""
    from evo.engine import classes as K

    c = curriculum_state(state)
    run = c.get("run") or {}
    if c.get(flag) or (run and run.get("status") not in ("blocked", "ended")):
        return False
    if run:
        c.setdefault("runs", []).append({k: v for k, v in run.items() if k != "base"})
    c[flag] = time.strftime("%Y-%m-%d %H:%M")
    new = K.start_run(state, policy, why=why)
    new.update({"queue": [BAD_TEST], "expect_first": "d1"})
    log_event({"event": "run_start", "fingerprint": new["fingerprint"], "policy": policy["version"],
               "champion": state["champion"]["name"], "previous": run.get("fingerprint")})
    save_state(state)
    return True


def run_start_235(state: dict) -> bool:
    """Patch 235: the run that decides by the lamps (POLICY_6) - ONLY on the Creator's word (never from the loop)."""
    from evo.engine import classes as K

    c = curriculum_state(state)
    run = c.get("run") or {}
    if c.get("run_235_started") or run.get("status") not in ("blocked", "ended"):
        return False
    c.setdefault("runs", []).append({k: v for k, v in run.items() if k != "base"})
    c["run_235_started"] = time.strftime("%Y-%m-%d %H:%M")
    new = K.start_run(state, K.POLICY_6, why="Tvorca 29.11 18:52: beh tried posiela pokus k sudcovi podľa lámp")
    new.update({"queue": [BAD_TEST], "expect_first": "d1"})
    log_event({"event": "run_start", "fingerprint": new["fingerprint"], "policy": "235-1",
               "champion": state["champion"]["name"], "previous": run.get("fingerprint")})
    save_state(state)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--champion", default="", help="first champion (a released nova_model_fp32.pt); only used when there is no state yet")
    ap.add_argument("--name", default="", help="its release name, e.g. NOVA-24M-v1")
    ap.add_argument("--smoke", action="store_true", help="one tiny attempt end to end; nothing is released, no state is kept")
    ap.add_argument("--max-cycles", type=int, default=0)
    ap.add_argument("--challenge", default="", help="comma list of checkpoints the judge compares with the champion before the loop starts")
    ap.add_argument("--intervention", default="", help="note that somebody had to step in (resets the days-without-help counter)")
    ap.add_argument("--start-generation", default="",
                    help="begin training this line of the ladder from scratch now instead of waiting for the plateau "
                         "(recorded as an intervention; the director must not be running)")
    ap.add_argument("--explore", type=int, default=0,
                    help="let the director do this many measurements of its own (noise, candidate architectures) before "
                         "anything else (recorded as an intervention; the director must not be running)")
    args = ap.parse_args(argv)
    if args.explore:
        st = load_state()
        if st is None:
            print("no state yet")
            return 2
        st["explore_budget"] = args.explore
        st["interventions"].append({"time": time.time(), "date": time.strftime("%Y-%m-%d %H:%M"), "note": f"asked for {args.explore} measurements of its own"})
        save_state(st)
        log_event({"event": "intervention", "note": f"explore {args.explore}"})
        print(f"the director will do {args.explore} measurements of its own first")
        return 0
    if args.start_generation:
        st = load_state()
        row = next((r for r in load_ladder() if r["line"] == args.start_generation), None)
        if st is None or row is None or row["line"] in st["grown"]:
            print("no state yet" if st is None else f"line {args.start_generation} is not in the ladder or was already tried")
            return 2
        if st.get("grow"):
            print(f"a generation is already being trained: {st['grow']['line']}")
            return 2
        st["grow"] = {**row, "since": time.time(), "segments": 0}
        note = f"generation {row['line']} started by hand: {json.dumps(row['override'])}"
        st["interventions"].append({"time": time.time(), "date": time.strftime("%Y-%m-%d %H:%M"), "note": note})
        save_state(st)
        log_event({"event": "grow_start", "line": row["line"], "override": row["override"], "by": "intervention"})
        print(note)
        return 0
    if args.intervention:
        st = load_state()
        if st is None:
            print("no state yet")
            return 2
        st["interventions"].append({"time": time.time(), "date": time.strftime("%Y-%m-%d %H:%M"), "note": args.intervention})
        save_state(st)
        log_event({"event": "intervention", "note": args.intervention})
        return 0

    dataset = Path(json.loads(Path("evo/engine/evo_state.json").read_text(encoding="utf-8"))["best_known"]["dataset"])
    world = World(dataset)
    DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        state = new_state(args.champion, args.name or "SMOKE-v1")
        global STATE, LOG
        STATE, LOG = DIR / "smoke_state.json", DIR / "smoke_log.jsonl"
        state["champion"]["scores"] = world.scores(args.champion)
        print("champion:", json.dumps(state["champion"]["scores"]))
        ok = True
        for name in ("gentle", "one-more-layer"):       # one way to learn and one change of its own structure
            rec = attempt(state, world, name, smoke=True)
            print(json.dumps(rec, ensure_ascii=False))
            ok = ok and rec.get("rc") == 0 and "verdict" in rec
        print(report(state))
        print("SMOKE OK" if ok else "SMOKE FAILED")
        return 0 if ok else 1

    import fcntl

    lock = (DIR / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("the director is already running")
        return 0
    state = load_state()
    if state is None:
        if not args.champion or not Path(args.champion).exists():
            print("no state yet: give the first champion with --champion and --name")
            return 2
        state = new_state(args.champion, args.name or Path(args.champion).parent.name)
        log_event({"event": "start", "champion": state["champion"]})
    recover(state)
    state.pop("halted", None)            # started again (by the Creator): the seal is checked at the next verdict
    save_state(state)

    def stop_now(*_):
        world.stop_children()
        state["current"] = None          # stopped on purpose: nobody is to blame
        save_state(state)
        log_event({"event": "stopped_by_signal"})
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop_now)
    for ck in [c for c in args.challenge.split(",") if c]:
        if Path(ck).exists() and gpu_is_free(world):
            rec = challenge(state, world, ck)
            print(f"challenge {ck}: {'released as ' + rec['released'] if rec.get('released') else 'rejected'}", flush=True)

    cycles = 0
    while not STOP.exists():
        what = cycle(state, world)
        what = idle_fallback(state, world, what) or what      # patch 222: an idle card does work of its own
        try:                                     # the Creator 18.11: the buffer is kept full between the steps
            # 7.12 (patch 246): while the card stands idle the local teachers are asked too, not only the remote ones
            # 8.12 (patch 250, the Creator: teacher hypotheses do not go to the card): only the remote teachers
            hyp_top_up(state, world, max_asks=2, teachers=HYP_REMOTE)
        except Exception as exc:
            log_event({"event": "hyp_buffer_failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
        write_report(state)
        print(f"{time.strftime('%Y-%m-%d %H:%M')} {what}", flush=True)
        if what in ("gpu_busy", "all_recipes_resting", "waiting_for_hypothesis") + RUN_WAIT:
            world.sleep(300)
        cycles += 1
        if args.max_cycles and cycles >= args.max_cycles:
            break
    world.wait_side(60)
    log_event({"event": "stopped"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
