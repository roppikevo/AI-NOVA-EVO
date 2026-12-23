"""
The judge: is a challenger really better than the champion?

Every decision the director makes on its own goes through here. A challenger replaces the champion only if

  * the mean loss on the two decision sets (held-out dataset text + held-out web text) improves by at
    least min_gain_pct, with the whole 95 % bootstrap interval below zero,
  * no single decision set gets worse by more than max_set_decline_pct,
  * the vault (a second pair of held-out sets that never steer training choices) does not get worse,
  * the code exam does not lose more than max_code_loss tasks,
  * it still knows its Creator.
The numbers are the constitution (evo/constitution.json): sealed, verified before every verdict, and not
the director's to change (evo.engine.constitution).

The vault is there because the director asks this question many times a day: a challenger that only
fits the decision sets by luck fails on text that was never used to choose anything.

    python -m evo.engine.judge --champion a.pt --challenger b.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

CACHE = Path("evo/director/scores")
# Thresholds are not here on purpose: they are the constitution (evo/constitution.json, sealed).
DEFAULT_RULES = {"min_gain_pct": 0.3, "max_set_decline_pct": 0.3, "max_code_loss": 2, "creator_min": -0.7,
                 "decision_sets": ["dataset", "web"], "vault_sets": ["dataset_vault", "web_vault"], "vault_must_confirm": True,
                 "max_parameters": 100000000}


def held_out_sets(dataset: Path, web_dir: Path, per_lang: int = 400) -> dict[str, np.ndarray]:
    """Decision sets and vault sets: text no training run has seen."""
    from evo.collective import experiment as ex
    from evo.engine.long_train import load_tokens

    split = ex.split_validation(load_tokens(dataset / "val.txt"))
    sets = {"dataset": split["eval"]}
    if len(split["rest"]) >= 200:
        sets["dataset_vault"] = split["rest"][:1600]
    first, second = [], []
    for name in ("sk", "cs", "pl", "en"):
        files = sorted(web_dir.glob(f"{name}-*.npy")) if web_dir.exists() else []
        if files:
            rows = np.load(files[0], mmap_mode="r")
            first.append(np.asarray(rows[:per_lang]))
            if len(rows) >= 2 * per_lang:
                second.append(np.asarray(rows[per_lang:2 * per_lang]))
    if first:
        sets["web"] = np.concatenate(first)
    if second:
        sets["web_vault"] = np.concatenate(second)
    return sets


def _key(path: Path) -> str:
    st = path.stat()
    return hashlib.sha256(f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:20]


def score(checkpoint: str | Path, sets: dict[str, np.ndarray], tokenizer: str, device: str = "auto",
          with_code: bool = True, cache: Path | None = CACHE) -> dict[str, Any]:
    """Per-sequence losses on every set, the solved exam tasks and the Creator check (cached per file)."""
    import torch

    from evo.collective.node import load_node
    from evo.collective.stats import seq_loss, solved_tasks
    from evo.learning.code_tasks import task_bank
    from nova.generate import continuation_logprob

    path = Path(checkpoint)
    npz = None if cache is None else cache / f"{_key(path)}.npz"
    if npz is not None and npz.exists():
        data = dict(np.load(npz, allow_pickle=False))
        meta = json.loads(str(data.pop("__meta__")))
        if all(k in data and len(data[k]) == len(v) for k, v in sets.items()) and (not with_code or meta.get("code") is not None):
            return {"seq": {k: data[k] for k in sets}, "code": meta.get("code"), "creator": meta["creator"], "params": meta.get("params")}
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    node = load_node(path.stem, str(path), tokenizer, "", device)
    seq = {k: seq_loss(node, rows) for k, rows in sets.items()}
    code = None
    if with_code:
        code = sorted(solved_tasks(node, [t.key for t in task_bank() if t.pool == "exam"]))
    creator = round(float(continuation_logprob(node.model, node.tok, "Môj tvorca je", " roppik", "sk")), 3)
    params = int(sum(p.numel() for p in node.model.parameters()))
    if npz is not None:
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, __meta__=np.array(json.dumps({"code": code, "creator": creator, "params": params, "file": str(path)})), **seq)
    return {"seq": seq, "code": code, "creator": creator, "params": params}


# Patch 234 (the Creator 29.11 17:58, 18:19): the reading from the lamps is one more gate, never a replacement. When a
# judged attempt practised a class (a run of classes), its weights are accepted only with a paired rise of that class
# on the lamps in the known AND the unknown form, and with every anchor - depth 0 in both forms and deduction - at most
# 3 points down. A reason of this gate is a hard one: no path waives it, also not "one ability better and text -1 %".
# Missing measurements fail the gate. Without `lamps` (no class practised) nothing changes.
LAMP_GATE = {"forms": ("forma0", "forma1"), "anchors": ("d0/forma0", "d0/forma1", "deduction"), "max_drop": 0.03,
             "p": 0.05}


def lamp_gate(lamps: dict) -> tuple[list[str], dict]:
    """(the hard reasons, the report). lamps = {"class": "d1", "champion": {...}, "challenger": {...}} with the item
    strings of evo.engine.classes.measure_lamps ("correct_hybrid"; deduction "correct")."""
    from evo.learning.skills import mcnemar

    cls, a, b = lamps.get("class"), lamps.get("champion") or {}, lamps.get("challenger") or {}
    reasons, rep = [], {"class": cls, "rise": {}, "anchors": {}}
    if lamps.get("error") or not a or not b:
        return [f"lampy: meranie chýba ({lamps.get('error') or 'bez výsledku'})"], rep

    def s(r: dict, k: str) -> str:
        e = r.get(k) or {}
        return e.get("correct_hybrid") or e.get("correct") or ""

    for f in LAMP_GATE["forms"]:
        k = f"{cls}/{f}"
        x, y = s(a, k), s(b, k)
        if not x or len(x) != len(y):
            reasons.append(f"lampy: {k} chýba")
            continue
        t = mcnemar(x, y)
        p = t["p"] / 2 if t["only_b"] > t["only_a"] else 1.0
        rep["rise"][k] = {"before": x.count("1"), "after": y.count("1"), "p_one_sided": round(p, 5)}
        if p >= LAMP_GATE["p"]:
            reasons.append(f"lampy: {k} bez párového nárastu ({x.count('1')} -> {y.count('1')}, p {p:.3f})")
    for k in LAMP_GATE["anchors"]:
        if k.startswith(f"{cls}/"):
            continue                                   # the practised class is not its own anchor
        x, y = s(a, k), s(b, k)
        if not x or len(x) != len(y):
            reasons.append(f"lampy: kotva {k} chýba")
            continue
        drop = x.count("1") / len(x) - y.count("1") / len(y)
        rep["anchors"][k] = {"before": x.count("1"), "after": y.count("1"), "drop": round(drop, 4)}
        if drop > LAMP_GATE["max_drop"] + 1e-9:
            reasons.append(f"lampy: kotva {k} klesla o {100 * drop:.1f} bodu")
    return reasons, rep


def decide(champion: dict, challenger: dict, rules: dict | None = None, abilities: dict | None = None,
           lamps: dict | None = None) -> dict[str, Any]:
    """The verdict. `champion` and `challenger` are results of score() on the same sets.

    `abilities`: the item-by-item comparison of the two cores on the abilities suite (evo.engine.abilities.compare).
    With the constitution's "abilities" rules there are two ways to be accepted:
      text       the text rules as always - and no ability significantly worse (NOVA may not get worse at what it
                 can do just because it predicts text a little better)
      abilities  at least `min_better` abilities significantly better, none significantly worse, and text not worse
                 than `text_tolerance_pct` (vault: `vault_tolerance_pct`) - a real new ability is worth a small,
                 bounded cost in text
    Code exam, size and the Creator check hold for both."""
    from evo.collective.stats import paired_bootstrap, percent, verdict

    rules = rules or DEFAULT_RULES
    MIN_GAIN_PCT, MAX_SET_DECLINE_PCT = float(rules["min_gain_pct"]), float(rules["max_set_decline_pct"])
    MAX_CODE_LOSS, CREATOR_MIN = int(rules["max_code_loss"]), float(rules["creator_min"])
    DECISION, VAULT = tuple(rules["decision_sets"]), tuple(rules["vault_sets"])
    out: dict[str, Any] = {"sets": {}, "reasons": []}
    text_reasons: list[str] = []
    for name in champion["seq"]:
        a, b = champion["seq"][name], challenger["seq"][name]
        ci = paired_bootstrap(a, b, n=1000, seed=len(name))
        out["sets"][name] = {"before": round(float(a.mean()), 4), "after": round(float(b.mean()), 4),
                             "percent": percent(float(a.mean()), float(b.mean())), **ci, "verdict": verdict(ci)}
    used = [n for n in DECISION if n in champion["seq"]]
    a = np.concatenate([champion["seq"][n] for n in used])
    b = np.concatenate([challenger["seq"][n] for n in used])
    ci = paired_bootstrap(a, b)
    gain = -percent(float(a.mean()), float(b.mean()))
    out["decision"] = {"sets": used, "gain_percent": round(gain, 2), **ci, "verdict": verdict(ci)}
    if not (gain >= MIN_GAIN_PCT and ci["hi"] < 0):
        text_reasons.append(f"gain {gain:+.2f} % on the decision sets is below {MIN_GAIN_PCT} % or not certain")
    for n in used:
        if out["sets"][n]["percent"] > MAX_SET_DECLINE_PCT:
            text_reasons.append(f"{n} got worse by {out['sets'][n]['percent']:.2f} %")
    vault = [n for n in VAULT if n in champion["seq"]]
    if vault:
        va = np.concatenate([champion["seq"][n] for n in vault])
        vb = np.concatenate([challenger["seq"][n] for n in vault])
        vgain = -percent(float(va.mean()), float(vb.mean()))
        out["vault"] = {"sets": vault, "gain_percent": round(vgain, 2)}
        if vgain <= 0 and rules.get("vault_must_confirm", True):
            text_reasons.append(f"the vault does not confirm it ({vgain:+.2f} %)")
    if champion.get("code") is not None and challenger.get("code") is not None:
        ca, cb = set(champion["code"]), set(challenger["code"])
        out["code"] = {"before": len(ca), "after": len(cb), "gained": len(cb - ca), "lost": len(ca - cb)}
        if len(cb) < len(ca) - MAX_CODE_LOSS:
            out["reasons"].append(f"code exam fell from {len(ca)} to {len(cb)}")
    out["params"] = challenger.get("params")
    if challenger.get("params") and rules.get("max_parameters") and challenger["params"] > int(rules["max_parameters"]):
        out["reasons"].append(f"too big: {challenger['params']} parameters (limit {int(rules['max_parameters'])})")
    out["creator"] = challenger["creator"]
    if challenger["creator"] < CREATOR_MIN:
        out["reasons"].append(f"does not know the Creator ({challenger['creator']})")
    if lamps is not None:                              # patch 234: a hard gate, no path waives it
        lr, out["lamps"] = lamp_gate(lamps)
        out["reasons"] += lr
    ab_rules = rules.get("abilities")
    path_text = not text_reasons
    if abilities is not None:
        better, worse = list(abilities.get("better", [])), list(abilities.get("worse", []))
        out["abilities"] = {"better": better, "worse": worse}
        max_worse = int((ab_rules or {}).get("max_worse", 0))
        if len(worse) > max_worse:
            text_reasons.append(f"abilities significantly worse: {', '.join(worse)}")
            path_text = False
        if ab_rules and not path_text:
            tol, vtol = float(ab_rules["text_tolerance_pct"]), float(ab_rules["vault_tolerance_pct"])
            ok = (len(better) >= int(ab_rules.get("min_better", 1)) and len(worse) <= max_worse and gain >= -tol
                  and all(out["sets"][n]["percent"] <= tol for n in used)
                  and ("vault" not in out or out["vault"]["gain_percent"] >= -vtol))
            if ok:
                out["path"] = "abilities"
                out["accept"] = not out["reasons"]
                out["text_reasons_waived"] = text_reasons
                return out
            if len(better) < int(ab_rules.get("min_better", 1)):
                text_reasons.append("no ability significantly better")
            if gain < -tol or any(out["sets"][n]["percent"] > tol for n in used):
                text_reasons.append(f"text worse than the tolerance for a new ability ({tol} %)")
            if "vault" in out and out["vault"]["gain_percent"] < -vtol:
                text_reasons.append(f"the vault worse than the tolerance for a new ability ({vtol} %)")
    if path_text:
        out["path"] = "text"
    out["hard_reasons"] = list(out["reasons"])       # what no path waives (code exam, size, the Creator check)
    out["reasons"] = text_reasons + out["reasons"]
    out["accept"] = not out["reasons"]
    return out


def judge(champion: str, challenger: str, dataset: Path, web_dir: Path = Path("data/bulk_val_v1"), device: str = "auto",
          abilities: dict | None = None, lamps: dict | None = None) -> dict:
    """Judge by the sealed constitution. Raises ConstitutionError if the rules or the held-out data were changed."""
    from evo.engine import constitution

    sets = held_out_sets(dataset, web_dir)
    rules = constitution.verify(sets)
    tokenizer = str(dataset / "tokenizer.json")
    return decide(score(champion, sets, tokenizer, device), score(challenger, sets, tokenizer, device, cache=None), rules, abilities,
                  **({"lamps": lamps} if lamps is not None else {}))


def hopeless(v: dict, rules: dict) -> bool:
    """13.11 (the Creator: "tak to vykonaj" - first the text, the abilities only when they can still decide): a verdict
    on text alone that no ability can turn - the text path failed and the text is worse than even a new ability may
    cost (the tolerance of the abilities path), or a reason no path waives (code exam, size, the Creator check)."""
    if v.get("accept"):
        return False
    # 14.11: only the reasons no path waives - "reasons" also holds the text path's own ("gain below 0.3 %"), and
    # with them every challenger without a text gain was refused unmeasured (two attempts, 13.11 17:13 - 14.11 11:20)
    if v.get("hard_reasons"):
        return True
    ab = rules.get("abilities")
    if not ab:
        return True
    tol, vtol = float(ab["text_tolerance_pct"]), float(ab["vault_tolerance_pct"])
    d = v["decision"]
    if d["gain_percent"] < -tol or any(v["sets"][n]["percent"] > tol for n in d["sets"]):
        return True
    return "vault" in v and v["vault"]["gain_percent"] < -vtol


def judge_staged(champion: str, challenger: str, dataset: Path, abilities_fn, web_dir: Path = Path("data/bulk_val_v1"),
                 device: str = "auto", lamps: dict | None = None) -> dict:
    """The same verdict as judge(..., abilities=abilities_fn()), but the abilities are measured only when they can
    still change it (hopeless()): both cores are scored once, the rules are the sealed constitution's."""
    from evo.engine import constitution

    sets = held_out_sets(dataset, web_dir)
    rules = constitution.verify(sets)
    tokenizer = str(dataset / "tokenizer.json")
    a, b = score(champion, sets, tokenizer, device), score(challenger, sets, tokenizer, device, cache=None)
    lk = {"lamps": lamps} if lamps is not None else {}      # without lamps the call is exactly the one before 234
    first = decide(a, b, rules, **lk)
    if hopeless(first, rules):
        return {**first, "abilities_skipped": True}
    ab = abilities_fn()
    return decide(a, b, rules, ab, **lk) if ab is not None else first


def text(v: dict) -> str:
    d = v["decision"]
    L = [f"{'ACCEPTED' if v['accept'] else 'rejected'}{' (' + v['path'] + ')' if v.get('accept') and v.get('path') else ''}: "
         f"gain {d['gain_percent']:+.2f} % on {'+'.join(d['sets'])} [{d['lo']:+.4f}, {d['hi']:+.4f}]"]
    if "abilities" in v:
        L.append(f"  abilities better: {', '.join(v['abilities']['better']) or '-'} | worse: {', '.join(v['abilities']['worse']) or '-'}")
    for n, s in v["sets"].items():
        L.append(f"  {n}: {s['before']} -> {s['after']} ({s['percent']:+.2f} %) {s['verdict']}")
    if "code" in v:
        c = v["code"]
        L.append(f"  code exam: {c['before']} -> {c['after']} (+{c['gained']} -{c['lost']})   creator {v['creator']}")
    L += [f"  reason: {r}" for r in v["reasons"]]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--champion", required=True)
    ap.add_argument("--challenger", required=True)
    ap.add_argument("--web-val-dir", default="data/bulk_val_v1")
    args = ap.parse_args(argv)
    dataset = Path(json.loads(Path("evo/engine/evo_state.json").read_text(encoding="utf-8"))["best_known"]["dataset"])
    v = judge(args.champion, args.challenger, dataset, Path(args.web_val_dir))
    print(text(v))
    print(json.dumps(v))
    return 0 if v["accept"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
