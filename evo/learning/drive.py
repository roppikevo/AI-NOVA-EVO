"""
Drive: what NOVA does about a weak or lost ability (evo.engine.abilities) - it does not rest while it got worse.

For the weakest abilities of the champion it builds verified practice material (the tasks are made by a program that
knows the answer: evo.learning.skills, evo.learning.rulelab) plus a replay of every other ability, so that what it
learns does not push out what it can already do, and turns it into an ordinary training recipe for the director.
The judge decides as always; with the constitution's "abilities" rules a significant new ability may cost a small,
bounded amount of text quality, and no ability may get significantly worse.

Each way of practising is a hypothesis about why the ability is weak:
  practice   the kind of data was missing (it worked for 5 of 7 kinds on 14.10)
  longer     it was there, but too little of it (twice the steps, a lower rate)
  gentle     the learning pushed other things out (lower rate, smaller share, more replay)
A way that failed for an ability on a champion is not tried again on it; the ways that worked before go first.
When every way failed, the director says so in its report - the ability needs a new hypothesis.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path("data/drive_v1")
MERGE_ALPHA = 0.5     # 1.11 experiment on v36 (intense control.pt): a=1.0 text +1.32 %, 0.7 +0.32 % not replicated, 0.5 and 0.35 pass the judge (chain/new 0.67 -> 0.775 / 0.76)

STRATEGIES = {
    "practice": {"steps": 6000, "lr": "1e-4", "focus": "0.5", "bulk": "0.5", "n_target": 20000, "n_replay": 2500},
    "longer": {"steps": 12000, "lr": "7e-5", "focus": "0.5", "bulk": "0.5", "n_target": 40000, "n_replay": 4000},
    "gentle": {"steps": 6000, "lr": "5e-5", "focus": "0.3", "bulk": "0.6", "n_target": 20000, "n_replay": 6000},
    # the core's own errors decide the material: the items where it fails (a feature value with a significantly
    # higher error rate - evo.engine.abilities.diagnose) make up most of the practice for that ability
    "focus-errors": {"steps": 6000, "lr": "1e-4", "focus": "0.5", "bulk": "0.5", "n_target": 20000, "n_replay": 2500,
                     "error_share": 0.7},
    # 1.11 (the Creator: "máš povolenie spraviť efektívnu úpravu"): concentrated practice - thinking experiment 2's
    # control (12000 steps, lr 1e-4, 70 % of the dataset part from the material, no teacher texts) raised chain
    # 0.59 -> 0.895 on new items, but every practice costs text (mostly the "dataset" set). So the trained core is
    # blended back with the champion it started from, w = a*new + (1-a)*champion (WiSE-FT): the new ability stays,
    # the text comes back. The judge decides as always, on the blended core.
    # 6.11 (the Creator: "sprav obe"): only low-rank packages learn (evo/learning/package_train.py), merged into the
    # weights afterwards. On v53 the whole-core practice cost the text ~1 %, the same practice as packages gained 1.07 %
    "package": {"steps": 3000, "lr": "1e-4", "focus": "0.5", "bulk": "0.5", "n_target": 20000, "n_replay": 2500,
                "package": 16, "merge": 0.0},
    "intense": {"steps": 12000, "lr": "1e-4", "focus": "0.7", "bulk": "0.5", "n_target": 20000, "n_replay": 2500,
                "merge": MERGE_ALPHA, "own_material_only": True},
    # 14.11 (the Creator: "áno" to the core choosing it itself): the target practised with the solver's way in the
    # core's thinking (evo.learning.thinking); packages, 4000 steps (H-T6: deduction after thinking is learned in 2000)
    "think": {"steps": 4000, "lr": "1e-4", "focus": "0.5", "bulk": "0.5", "n_target": 6000, "n_replay": 2500,
              "package": 16, "merge": 0.0, "think": True},
}
MAX_TARGETS = 3


def family(metric: str) -> tuple[str, str]:
    """'skills/ordering/form' -> ('skills', 'ordering'); 'rulelab/deeper' -> ('rulelab', 'deeper')."""
    parts = metric.split("/")
    return parts[0], parts[1]


def targets_of(deficits: list[dict]) -> list[str]:
    """The abilities to practise now: the first deficits, one entry per skill kind (new and form share the kind)."""
    out: list[str] = []
    for d in deficits:
        fam, name = family(d["metric"])
        key = f"{fam}/{name}" if fam == "skills" else "rulelab"
        if key not in out:
            out.append(key)
        if len(out) >= MAX_TARGETS:
            break
    return out


def _accept_pattern(pattern: dict | None, share: float):
    """Keep every item with the failing feature value and only enough of the others that it makes `share`."""
    if not pattern:
        return None
    key, value = pattern["feature"], str(pattern["value"])
    rate = pattern.get("items", 50) / 200                  # how common the value is among exam items
    keep_other = min(1.0, rate * (1 - share) / max(1e-6, share * (1 - rate)))

    def accept(item: dict, seed: int) -> bool:
        feats = {"lang": item.get("lang"), **item.get("feat", {})} if "feat" in item else item
        if str(feats.get(key)) == value:
            return True
        return random.Random(seed * 7919).random() < keep_other
    return accept


def build_material(targets: list[str], strategy: str, root: Path = ROOT, seed: int = 0, pattern: dict | None = None,
                   pattern_target: str | None = None, forms: tuple[int, ...] | None = None) -> Path:
    """Practice for the targets + replay of every other skill kind and of RuleLab; verified by construction.
    With a pattern (focus-errors) the practice for `pattern_target` is drawn mostly from the failing cases."""
    from evo.learning import rulelab, skills

    s = STRATEGIES[strategy]
    from evo.learning import skills as _skills

    forms = tuple(forms or _skills.TRAIN_FORMS)
    if 1 in forms:
        raise ValueError("form 1 is the exam's unknown form - never in any material")
    name = f"{strategy}-{'-'.join(t.replace('/', '_') for t in targets)}-tr2"    # -tr2: with the thinking replay (19./20.11)
    if forms != tuple(_skills.TRAIN_FORMS):
        name += "-wide"
    if pattern:
        name += f"-{pattern['feature']}-{pattern['value']}".replace(" ", "")
    out_dir = Path(root) / name
    out = out_dir / "material.jsonl"
    if out.exists() and out.stat().st_size > 0:
        return out_dir
    tmp = Path(root) / "_parts" / name
    rows: list[str] = []
    if s.get("think"):                                # 14.11: the targets with their way in thinking (evo.learning.thinking)
        from evo.learning import thinking

        for t in targets:
            if can_think_for(t):
                rows += thinking.rows(t.split("/")[1], s["n_target"], seed)
    if not s.get("think"):                            # 19.11: the thinking is replayed too, or every training wears it away
        from evo.learning import thinking            # (conflict only: deduction stays out of every material - transfer;
                                                     # its thinking comes with the common rows, data/think_replay_v1)
        rows += thinking.rows("conflict", max(200, s["n_replay"] // 5), seed=4242 + seed % 1000)
        # 20.11: after v59 (chain-think 0.988) the wide drives wore the chains away (5 of 13 refused) - chains with twice
        # the traps are replayed too (their topic is deduction-chain; the plain one-step deduction stays out)
        k = max(50, s["n_replay"] // 20)
        rows += thinking.chain_rows_mixed({"all-then": k, "none": k, "converse-trap": 2 * k}, start=12_000_000 + (seed % 1000) * 10_000)
    for kind in skills.KINDS:
        if kind == "deduction":
            continue                                  # kept out of every material: it measures transfer
        if s.get("think") and f"skills/{kind}" in targets:
            continue                                  # its practice is the thinking above
        n = s["n_target"] if f"skills/{kind}" in targets else s["n_replay"]
        acc = _accept_pattern(pattern, s.get("error_share", 0.7)) if pattern_target == f"skills/{kind}" else None
        p = skills.material(kind, n, tmp, start=seed * 1_000_000 % 500_000, forms=forms, accept=acc)
        rows += p.read_text(encoding="utf-8").splitlines()
    n = s["n_target"] if "rulelab" in targets else s["n_replay"]
    acc = _accept_pattern(pattern, s.get("error_share", 0.7)) if pattern_target == "rulelab" else None
    p = rulelab.material("qa", n, tmp, accept=acc)
    rows += p.read_text(encoding="utf-8").splitlines()
    random.Random(seed).shuffle(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out_dir


def can_think_for(target: str) -> bool:
    """A target the "think" way can practise: a skill kind with a way-writer (evo.learning.thinking.KINDS)."""
    from evo.learning import thinking

    parts = target.split("/")
    return parts[0] == "skills" and len(parts) > 1 and parts[1] in thinking.KINDS


def recipe(targets: list[str], strategy: str, material_dir: Path, wide: bool = False) -> tuple[str, dict]:
    s = STRATEGIES[strategy]
    name = f"drive:{strategy}:{'+'.join(t.split('/')[-1] for t in targets)}" + ("~wide" if wide else "")
    extra = str(material_dir) if s.get("own_material_only") else f"data/teacher_v1,data/web_v1,data/self_v2,data/think_replay_v1,{material_dir}"
    rec = {"steps": s["steps"], "drive": {"strategy": strategy, "targets": targets},
           "flags": {"--lr": s["lr"], "--bulk-frac": s["bulk"], "--code-frac": "0.03",
                     "--extra-dirs": extra, "--focus": f"dir:{material_dir}", "--focus-frac": s["focus"]}}
    # 1.11 evening: every way is blended back (patch 154) - after v37 the unblended ways cost the text +0.7..2.6 % in
    # every one of 6 attempts (all refused), the blended intense ones +0.05..-0.11 % (one accepted: v37)
    rec["merge"] = float(s.get("merge", MERGE_ALPHA))
    if s.get("package"):                              # 6.11: packages only, nothing to blend back
        # (SNLI in data/nli_v1, CC BY-SA 4.0, was tested 6.11 as half of the practice: conflict 0.56 vs 0.593 without
        # it, recall/new 0.70 vs 0.767, text -0.78 % vs -1.07 % - it did not help, so it is not added)
        rec.update({"trainer": "package", "package": int(s["package"]), "material": str(material_dir)})
        rec.pop("merge", None)
    return name, rec


RECENT_DECAY = 0.5     # weight of a win halves with every newer drive win (patch 155)


def recent_wins(state: dict) -> dict[str, float]:
    """Drive wins on the champion's own line, the newest counting most: 1, 0.5, 0.25, ... (2.11, the Creator: "nasaď
    a skúsime" - the 15 old wins of longer from 53M kept the ways that no longer win on 88M in front of intense)."""
    import re

    line = re.sub(r"-v\d+$", "", (state.get("champion") or {}).get("name", ""))
    out: dict[str, float] = {}
    w = 1.0
    for h in reversed(state.get("history", [])):
        r = str(h.get("recipe") or "")
        if h.get("released") and r.startswith("drive:") and re.sub(r"-v\d+$", "", str(h.get("champion") or "")) == line:
            k = r.split(":")[1]
            out[k] = out.get(k, 0.0) + w
            w *= RECENT_DECAY
    return out


REST_AFTER = 4         # tries on this line without a win since its last one ... (patch 156)
REST_H = 48.0          # ... and the way rests this long after its last try (then it gets one more chance)


def _line(name: str) -> str:
    import re

    return re.sub(r"-v\d+$", "", str(name or ""))


def resting(state: dict, way: str, now: float | None = None) -> bool:
    """3.11 (the Creator: "súhlasím"): a way that keeps failing on the champion's own line rests - since the blend
    (patches 153/154) practice, longer, gentle and focus-errors had ~20 tries and no win, ~25 min of the card each.
    The way that won most recently on the line never rests."""
    import time as _t

    if way == order(state)[0]:
        return False
    line = _line((state.get("champion") or {}).get("name", ""))
    fails, last = 0, None
    for h in reversed(state.get("history", [])):
        r = str(h.get("recipe") or "")
        if not r.startswith(f"drive:{way}:") or _line(h.get("champion")) != line:
            continue
        if h.get("released"):
            break
        fails += 1
        if last is None:
            try:
                last = _t.mktime(_t.strptime(str(h.get("date")), "%Y-%m-%d %H:%M"))
            except Exception:
                last = None
    if fails < REST_AFTER:
        return False
    now = _t.time() if now is None else now
    return last is None or now - last < REST_H * 3600


def order(state: dict) -> list[str]:
    """Ways that won recently on this line go first; the old win counts only break ties."""
    wins, recent = state.get("drive_wins", {}), recent_wins(state)
    return sorted(STRATEGIES, key=lambda k: (-recent.get(k, 0.0), -int(wins.get(k, 0)), list(STRATEGIES).index(k)))


def next_try(state: dict, champion: str, targets: list[str]) -> str | None:
    tried = state.setdefault("drive", {}).setdefault(champion, {})
    key = "+".join(targets)
    done = set(tried.get(key, []))
    return next((s for s in order(state) if s not in done), None)


def note_try(state: dict, champion: str, targets: list[str], strategy: str) -> None:
    state.setdefault("drive", {}).setdefault(champion, {}).setdefault("+".join(targets), []).append(strategy)


def summary(state: dict, champion: str) -> dict:
    return {"tried": state.get("drive", {}).get(champion, {}), "wins": state.get("drive_wins", {})}


if __name__ == "__main__":
    print(json.dumps(STRATEGIES, indent=1))
