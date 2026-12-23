"""Patch 229 (the Creator 28.11 13:25-13:27, 18:09, 18:56): the commitment of the pair - the one change of the mechanism.

229-2 was an invalid test (18:56): the loss was only on the seven tokens of the sentence, so the core wrote the
commitment and never learnt to close the thinking (91 % cut at 80 tokens). 229-3 is the one corrected run: a new zero
package, the same stored rows, the loss on the sentence AND the one </think> right after it, the same cap of 80, the
last named pair counted, and cut thinking over 5 % is a fall like an anchor. If it falls, the project ends.

The runs of depths on v61 are closed. What is missing is the step that writes the right indices and from which the
answer could be read: the thinking names facts, the answer is the likelihood of the option's sentence, and the
thinking's own numbers are right on 80 of 200 depth-0 gate items (the answer agrees with them on 63 of 198).

One run under a sealed policy (POLICY), nothing else:
- v61's trunk frozen, a rank-16 package on the last block only, zero at the start (the output is v61's);
- the material: plain depth 0, both directions (the chain starts from "on" and from "off" half and half), new seeds,
  never a gate, probe or judge item (so never the 19);
- each row: the whole question, v61's OWN thinking on it (greedy, as the probe thinks, stored - never generated again
  while learning), then the whole commitment " rozpor: x a y." / " contradiction: x and y." with the solver's pair;
  the loss is only on the commitment's tokens (`loss_from`), zero on the question and the thinking;
- no row is left out: when a row is over the trainer's 128 tokens only the BEGINNING of the thinking is cut (its end
  stays); if the question and the commitment alone do not fit, the material stops;
- before the run five checks (`check`); the run refuses without them passed under the same fingerprint;
- the probe at 200, 500 and 1000 steps on the same gate items; the first fall of an anchor stops the rest;
- anchors: the depth-0 probe and deduction, neither more than 3 points down; depth 1 only reported;
- success: the explicitly right indices on the depth-0 gate items rise, paired (McNemar one-sided p < 0.05) AND to at
  least 100 of 200; 100 without the paired rise is not enough; a rise of the probe is not asked;
- nothing is released, the judge is not asked, the champion stays, the checkpoint is never deleted;
- after a success: a second run from zero (a new package of zeros on the same frozen v61, new material seeds) under
  the same fingerprint - never started by itself. No success: the project ends - no larger core, no new recipe.

    python -m evo.engine.commit_run material --seed 1         # rows (v61 thinks; no weight changes)
    python -m evo.engine.commit_run check --seed 1            # the five checks before any training
    python -m evo.engine.commit_run run --seed 1              # base probe, 200, 500, 1000 steps with probes, verdict
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from evo.engine import classes as K

POLICY = {
    "version": "229-3",
    "name": "záväzok dvojice",
    "init": "champion v61 (evo/releases/NOVA8-88M-v3-v61/nova_model_fp32.pt)",
    "trunk": "zmrazený; prídavok len na poslednom bloku (last_blocks 1), hodnosť 16, na začiatku nula",
    "material": {"class": "d0", "directions": "štart reťaze zo „svieti“ aj „nesvieti“ pol na pol", "rows": 3000,
                 "thinking": "uložená vlastná stopa v61 na novej úlohe (greedy, cap ako sonda); pri učení sa negeneruje",
                 "target": "tokeny vety záväzku s dvojicou riešiča a jediný bezprostredný </think> (loss_from); nič iné",
                 "stored": "tie isté uložené stopy v61 (s{seed}/thoughts.json), nikdy znova generované",
                 "never": "úlohy brány, sondy (všetky triedy), sudcu - teda ani tých 19",
                 "max_tokens": 128,
                 "too_long": "riadok sa nevynecháva: otázka a veta záväzku ostávajú celé, skráti sa len začiatok "
                             "premýšľania; ak sa nezmestia ani bez premýšľania, materiál sa zastaví"},
    "recipe": {"id": "zavazok-r16-k", "lr": "5e-5", "steps": 1000, "rank": 16, "last_blocks": 1, "batch": 16,
               "probe_at": [200, 500, 1000]},
    "checks": ["riadky celé, skrátené len začiatky premýšľania, pol na pol po skrátení",
               "strata len na tokenoch vety záväzku (jeden riadok dávky)",
               "extraktor 228: 20 stôp so správnou príponou -> tá dvojica, 20 so zlou -> nie správna",
               "3 kroky na CPU menia len poslednú vrstvu prídavku, kmeň v61 sa nemení; riaditeľ beh nespúšťa",
               "premýšľanie v materiáli je uložená stopa, učenie ho negeneruje"],
    "probe": "brána: d0 (200), deduction (200), d1 (155, len hlásená), recall-form (len hlásená); premýšľanie ako sonda",
    "anchors": {"d0": 0.03, "deduction": 0.03},
    "cut_max": {"d0": 0.05, "deduction": 0.05},
    "cap": 80,
    "reported": ["d1", "recall-form", "zaver_odvodeny"],
    "success": {"metric": "výslovne správne indexy na d0, posledná uvedená dvojica (posledná veta záväzku, inak stĺpec 228)",
                "paired": "McNemar jednostranne p < 0.05", "at_least": 100, "of": 200},
    "outcomes": {
        "success": "indexy stúpli párovo aj na aspoň 100 a kotvy držia -> sudca sa nemení; druhý beh od nuly "
                   "(nový nulový prídavok, nové semienka, ten istý odtlačok) sa sám nespúšťa",
        "anchor_fell": "padla sonda d0 alebo deduction o viac ako 3 body, alebo odrezané premýšľanie nad 5 % -> projekt sa končí; ďalšia oprava, iná hodnosť ani čítanie prvej dvojice sa neuznajú",
        "no_rise": "indexy nestúpli párovo na aspoň 100 -> projekt sa končí; nie väčšie jadro, nie nový recept",
    },
    "release": "nič sa nevydáva, sudca sa nevolá, šampión ostáva, checkpoint sa nemaže",
}
FP = K.fingerprint(POLICY)
END = "</think>"                  # 229-3: the one end of the thinking right after the commitment (the probe's stop)
LOG = Path("evo/director/commit.jsonl")
KEPT = Path("evo/director/kept")
MAT = Path("data/drive_v1/commit")
SEED_BASE = 71_000_000            # own range: the class material (_rows_like) is CURR_SEED + 3M .. 63M


def log(rec: dict) -> None:
    K._write(LOG, {"policy": FP, **rec})


def commitment(it: dict, pair: tuple[int, int]) -> str:
    x, y = pair
    return f"rozpor: {x} a {y}." if it["lang"] == "sk" else f"contradiction: {x} and {y}."


def solver_pair(it: dict) -> tuple[int, int] | None:
    from evo.learning import logic2

    v = logic2.conflict_pairs([(tuple(a), tuple(b)) for a, b in it["struct"]["rules"]], [tuple(f) for f in it["struct"]["facts"]])
    return tuple(sorted((v[0][0] + 1, v[0][1] + 1))) if len(v) == 1 else None


def avoid_prompts() -> set:
    from evo.engine import abilities as A
    from evo.learning import skills

    out = {e["prompt"] for e in skills.exam_items("conflict", 400)} \
        | {e["prompt"] for e in skills.exam_items("conflict", 200, start=1000)} | A.gate_prompts()
    for cls in ("d0", "d1", "d2", "d3", "start-off", "start-on"):
        out |= {it["prompt"] for it in K.pool(cls)}
    return out


def material_items(n: int, seed: int, avoid: set | None = None) -> list[dict]:
    """n new depth-0 items with exactly one valid pair, the chain's start "on" and "off" half and half."""
    from evo.learning import skills

    avoid = avoid_prompts() if avoid is None else avoid
    s = SEED_BASE + seed * 200_000
    out, side = [], {"on": 0, "off": 0}
    tries = 0
    while len(out) < n and tries < 100 * n:
        tries += 1
        it = skills.item("conflict", s, 0)
        s += 1
        if it["prompt"] in avoid:
            continue
        f = K.feats(it)
        if not K.member("d0", f) or not solver_pair(it):
            continue
        if side[f["start"]] >= (n + 1) // 2:
            continue
        side[f["start"]] += 1
        out.append(it)
    return out


class TooLong(Exception):
    """The question and the commitment alone are over the trainer's tokens: the material stops."""


def rows_of(items: list[dict], thoughts: list[str], ntok=None, max_tokens: int = 128) -> tuple[list[dict], dict]:
    """The material rows: the whole question, the core's own thinking, the whole commitment (the only loss).
    ntok(text, lang) -> the trainer's token count (with the language id). No row is left out: a row over max_tokens
    loses only the beginning of its thinking (cut at a space, its end stays); TooLong if even no thinking is too long."""
    rows, count = [], {"rows": 0, "shortened": 0, "start": {"on": 0, "off": 0}, "lang": {}}
    for it, t in zip(items, thoughts):
        pair = solver_pair(it)
        q, tail = it["prompt"] + "\n", " " + commitment(it, pair) + END
        th = t.strip()

        def fit(body, q=q, tail=tail, lang=it["lang"]):
            return ntok is None or ntok(q + "<think>" + body + tail, lang) <= max_tokens

        if not fit(""):
            raise TooLong(it["prompt"])
        short = False
        while th and not fit(th):
            cut = th.find(" ", 1)
            th = th[cut + 1:] if cut > 0 else ""
            short = True
        head = "<think>" + th
        rows.append({"prompt": it["prompt"], "text": head + tail, "lang": it["lang"], "topic": "commit",
                     "loss_from": len(q + head), "pair": list(pair), "shortened": short})
        count["rows"] += 1
        count["shortened"] += short
        count["start"][K.feats(it)["start"]] += 1
        count["lang"][it["lang"]] = count["lang"].get(it["lang"], 0) + 1
    return rows, count


def last_pair(thought: str):
    """229-3: the LAST commitment the thinking names ("rozpor: x a y" / "contradiction: x and y"); without one the
    explicit pair of 228 (v61 never writes the sentence, so its count stays 80)."""
    import re

    ms = re.findall(r"(?:rozpor|contradiction):\s*(\d)\s*(?:a|and)\s*(\d)", thought)
    return tuple(sorted((int(ms[-1][0]), int(ms[-1][1])))) if ms else K.explicit_pair(thought)


def verdict(base: dict, now: dict, policy: dict = POLICY) -> dict:
    """The decision of the policy (pure): anchors and cut thinking first, then the paired rise of the explicitly
    right indices (the last named pair)."""
    fell = [s for s, drop in policy["anchors"].items()
            if (base.get(s) or {}).get("accuracy") is not None and (now.get(s) or {}).get("accuracy") is not None
            and now[s]["accuracy"] < base[s]["accuracy"] - drop - 1e-9]
    fell += [f"cut:{s}" for s, mx in policy.get("cut_max", {}).items()
             if ((now.get(s) or {}).get("cut") or 0) > mx + 1e-9]
    b, a = (base.get("d0") or {}).get("correct_last"), (now.get("d0") or {}).get("correct_last")
    t = K.one_sided(b, a) if b and a else None
    rose = bool(t) and t["p_better"] < 0.05 and a.count("1") >= policy["success"]["at_least"]
    outcome = "anchor_fell" if fell else ("success" if rose else "no_rise")
    return {"fell": fell, "indices": t and {k: t[k] for k in ("before", "after", "only_a", "only_b", "p_better")},
            "indices_right": a and a.count("1"), "outcome": outcome, "text": policy["outcomes"][outcome]}


def wrong_of(it: dict, right) -> tuple[int, int]:
    import itertools

    return next(p for p in itertools.combinations(range(1, len(it["struct"]["facts"]) + 1), 2) if p != right)


def extractor_check(items: list[dict], thoughts: list[str], n: int = 20) -> dict:
    """Check 3: the explicit pair of 228 after a suffix - the right suffix wins over another pair earlier in the
    thinking; a wrong suffix is never counted right."""
    import itertools

    good, bad = [], []
    for it, t in zip(items, thoughts):
        right = solver_pair(it)
        before = K.explicit_pair(t)
        if len(good) < n and before and before != right:            # another pair named earlier
            got = last_pair(t.strip() + " " + commitment(it, wrong_of(it, right)) + " " + commitment(it, right))
            good.append(got == right and K.pair_right(it, got))
        if len(bad) < n:
            nobs = len(it["struct"]["facts"])
            wrong = next(p for p in itertools.combinations(range(1, nobs + 1), 2) if p != right)
            got = last_pair(t.strip() + " " + commitment(it, right) + " " + commitment(it, wrong))
            bad.append(got == wrong and not K.pair_right(it, got))
    return {"right_suffix": sum(good), "right_of": len(good), "wrong_suffix_not_right": sum(bad), "wrong_of": len(bad),
            "ok": len(good) == n and all(good) and len(bad) == n and all(bad)}


def _probe(checkpoint: str, tokenizer: str) -> dict:
    """The same probe as the runs of classes (d1's sets: d1, d0, deduction, recall-form), with the columns of 228;
    229-3: on d0 also the last named pair (the same greedy thinking once more, kept, nothing else changes)."""
    from evo.engine import abilities as A

    out = K.measure_probe(checkpoint, tokenizer, "d1", K.POLICY)
    items = K.pool("d0")
    e = A.measure_think(checkpoint, tokenizer, len(items), items=items, keep_thoughts=True) or {}
    th = e.get("thoughts") or []
    last = "".join(str(int(K.pair_right(it, last_pair(t)))) for it, t in zip(items, th))
    out["d0"].update({"correct_last": last, "zaver_posledny": round(last.count("1") / max(1, len(last)), 4),
                      "same_probe": e.get("correct") == out["d0"].get("correct"),
                      "examples": [t[:160] for t in th[:3]]})
    return out


def _summary(p: dict) -> dict:
    return {s: {k: v for k, v in e.items() if not k.startswith("correct")} for s, e in p.items()}


def _ctx(seed: int) -> tuple[dict, str, str, Path]:
    st = json.loads(Path("evo/director/state.json").read_text(encoding="utf-8"))
    ds = Path(json.loads(Path("evo/engine/evo_state.json").read_text(encoding="utf-8"))["best_known"]["dataset"])
    return st, st["champion"]["checkpoint"], str(ds / "tokenizer.json"), MAT / f"s{seed}k"


def stored(seed: int) -> Path:
    """The thinking v61 wrote for the material of this seed (229-2), reused as it is by 229-3."""
    return MAT / f"s{seed}" / "thoughts.json"


def cmd_material(seed: int) -> int:
    import torch

    from evo.engine import abilities as A
    from nova.generate import load_checkpoint_model
    from nova.tokenizer import NovaTokenizer

    st, ck, tokp, mat = _ctx(seed)
    tok = NovaTokenizer.load(tokp)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = material_items(POLICY["material"]["rows"], seed)
    t0 = time.time()
    if stored(seed).exists():                         # 229-3: the same stored traces, never generated again
        thoughts = json.loads(stored(seed).read_text(encoding="utf-8"))
        if len(thoughts) != len(items):
            print("the stored traces do not match the items - nothing is written")
            return 3
    else:
        model, _ = load_checkpoint_model(ck)
        model = model.float().to(dev).eval()
        with torch.no_grad():
            thoughts = [A.think_once(model, tok, it, dev) for it in items]
        del model
    try:
        rows, count = rows_of(items, thoughts, ntok=lambda s, lang: 1 + len(tok.encode(s)),
                              max_tokens=POLICY["material"]["max_tokens"])
    except TooLong as e:
        log({"event": "commit_material_stopped", "seed": seed, "too_long": str(e)[:200]})
        print("STOP: otázka a veta záväzku sa nezmestia do 128 tokenov ani bez premýšľania:", str(e)[:200])
        return 3
    mat.mkdir(parents=True, exist_ok=True)
    (mat / "material.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (mat / "thoughts.json").write_text(json.dumps(thoughts, ensure_ascii=False), encoding="utf-8")
    count.update({"items": len(items), "minutes": round((time.time() - t0) / 60, 1), "stored": stored(seed).exists()})
    log({"event": "commit_material", "seed": seed, "dir": str(mat), **count})
    print(json.dumps(count, ensure_ascii=False), flush=True)
    return 0 if len(rows) == POLICY["material"]["rows"] == len(items) else 3


def cmd_check(seed: int) -> int:
    import os
    import re
    import tempfile

    import torch

    from evo.learning import package_train, retrieval_train
    from nova.tokenizer import NovaTokenizer

    st, ck, tokp, mat = _ctx(seed)
    tok = NovaTokenizer.load(tokp)
    res = {}
    # 1 - the rows are whole, only beginnings of the thinking are cut, half and half after that
    rows = [json.loads(line) for line in (mat / "material.jsonl").read_text(encoding="utf-8").splitlines()]
    items = material_items(POLICY["material"]["rows"], seed)
    thoughts = json.loads((mat / "thoughts.json").read_text(encoding="utf-8"))
    same_stored = not stored(seed).exists() or thoughts == json.loads(stored(seed).read_text(encoding="utf-8"))

    def whole(r, it, t):
        tail = " " + commitment(it, solver_pair(it)) + END
        kept = r["text"][len("<think>"):r["loss_from"] - len(r["prompt"]) - 1]
        return (r["prompt"] == it["prompt"] and (r["prompt"] + "\n" + r["text"])[r["loss_from"]:] == tail
                and t.strip().endswith(kept) and 1 + len(tok.encode(r["prompt"] + "\n" + r["text"])) <= 128)

    starts = [K.feats(it)["start"] for it in items]
    res["1_riadky"] = {"rows": len(rows), "items": len(items), "shortened": sum(r["shortened"] for r in rows),
                       "on": starts.count("on"), "off": starts.count("off"),
                       "same_stored_traces": same_stored,
                       "ok": same_stored and len(rows) == len(items) == POLICY["material"]["rows"]
                       and all(whole(r, it, t) for r, it, t in zip(rows, items, thoughts))
                       and abs(starts.count("on") - starts.count("off")) <= 1}
    # 2 - the loss only on the commitment's tokens (one row of a batch, the trainer's own code)
    r0 = retrieval_train.rows_of(mat)[0]
    x, tgt = package_train.targets(*package_train.encode_rows(tok, [r0]))
    live = [int(v) for v in tgt[0] if int(v) != -100]
    want = tok.encode(r0[0])[len(tok.encode(r0[0][:r0[2]])):]
    res["2_strata"] = {"tokens_with_loss": len(live), "of_tokens": int(x.shape[1]), "text": tok.decode(live),
                       "last_token_is_end": bool(live) and live[-1] == 11,
                       "ok": live == want and bool(live) and live[-1] == 11 and tok.encode("</think>") == [11]
                       and tok.encode("<think>") == [10] and live.count(11) == 1
                       and tok.decode(live[:-1]).strip() == r0[0][r0[2]:].replace(END, "").strip()}
    # 3 - the extractor of 228 on the stored traces of the gate (v61, analyza3)
    P = json.loads(Path(os.path.expanduser("~/nova-agent/outbox/analyza3-d0.json")).read_text(encoding="utf-8"))["per_item"]["v61"]
    res["3_extraktor"] = extractor_check(K.pool("d0"), [e["why"] for e in P])
    # 4 - three steps on the CPU: only the last block's package moves, v61's trunk is untouched; no director path
    tmp = Path(tempfile.mkdtemp(prefix="commit-check-")) / "three.pt"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    rc = subprocess.run([sys.executable, "-m", "evo.learning.package_train", "--init", ck, "--out", str(tmp), "--material",
                         str(mat), "--steps", "3", "--lr", POLICY["recipe"]["lr"], "--rank", "16", "--seed", str(seed),
                         "--batch", "4", "--last-blocks", "1"], env=env).returncode
    a = torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]
    b = torch.load(tmp, map_location="cpu", weights_only=False)["model_state_dict"] if tmp.exists() else {}
    nb = 1 + max(int(m.group(1)) for k in a if (m := re.match(r"blocks\.(\d+)\.", k)))
    allowed = re.compile(r"^blocks\.%d\.(fc_a|fc_b|fc_out|mixer\.out)\.(weight|bias)$" % (nb - 1))
    changed = sorted(k for k in a if k in b and not torch.equal(a[k], b[k]))
    director = Path("evo/engine/director.py").read_text(encoding="utf-8")
    res["4_kroky"] = {"rc": rc, "changed": changed, "same_keys": set(a) == set(b), "out": str(tmp),
                      "director_mentions": director.count("commit_run"),
                      "ok": rc == 0 and set(a) == set(b) and bool(changed) and all(allowed.match(k) for k in changed)
                      and director.count("commit_run") == 0}
    # 5 - the thinking in the material is the stored trace; learning never generates
    src = Path(package_train.__file__).read_text(encoding="utf-8")
    gen = sum(src.count(w) for w in ("think_once", "Writer(", "generate("))
    res["5_stopa"] = {"generate_in_trainer": gen, "ok": res["1_riadky"]["ok"] and gen == 0}
    res["all_ok"] = all(v["ok"] for k, v in res.items() if k[0].isdigit())
    (mat / "checks.json").write_text(json.dumps({"policy": FP, **res}, ensure_ascii=False), encoding="utf-8")
    log({"event": "commit_checks", "seed": seed, **{k: v["ok"] for k, v in res.items() if k[0].isdigit()}})
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0 if res["all_ok"] else 4


def cmd_run(seed: int) -> int:
    st, ck, tokp, mat = _ctx(seed)
    chk = mat / "checks.json"
    c = json.loads(chk.read_text(encoding="utf-8")) if chk.exists() else {}
    if c.get("policy") != FP or not c.get("all_ok"):
        print("the checks did not pass under this fingerprint - nothing trains")
        return 2
    r = POLICY["recipe"]
    out = KEPT / f"commit-{r['id']}-s{seed}.pt"
    if out.exists() or Path(f"{out}.resume").exists():
        print(f"{out} exists - a run is never repeated over its checkpoint")
        return 2
    log({"event": "commit_start", "seed": seed, "init": ck, "out": str(out)})
    base = _probe(ck, tokp)
    log({"event": "commit_base", "probe": base})
    print("base", json.dumps(_summary(base), ensure_ascii=False), flush=True)
    cmd = [sys.executable, "-m", "evo.learning.package_train", "--init", ck, "--out", str(out), "--material", str(mat),
           "--steps", str(r["steps"]), "--lr", r["lr"], "--rank", str(r["rank"]), "--seed", str(seed),
           "--batch", str(r["batch"]), "--last-blocks", str(r["last_blocks"])]
    res = None
    for step in r["probe_at"]:
        extra = (["--pause-at", str(step)] if step < r["steps"] else []) + \
                (["--resume", f"{out}.resume"] if Path(f"{out}.resume").exists() else [])
        rc = subprocess.run(cmd + extra).returncode
        got = Path(f"{out}.s{step}.pt") if step < r["steps"] else out
        if rc != 0 or not got.exists():
            log({"event": "commit_crash", "step": step, "rc": rc})
            print(f"training stopped at {step} (rc {rc}) - counted as nothing, the run is not repeated by itself")
            return 1
        now = _probe(str(got), tokp)
        res = verdict(base, now)
        log({"event": "commit_probe", "step": step, "checkpoint": str(got), "probe": now, "verdict": res})
        print(step, json.dumps(_summary(now), ensure_ascii=False), json.dumps(res, ensure_ascii=False), flush=True)
        if res["fell"]:
            break
    log({"event": "commit_end", "seed": seed, "outcome": res["outcome"], "text": res["text"]})
    print("KONIEC:", res["outcome"], "-", res["text"])
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["policy", "material", "check", "run"])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    print(json.dumps({"fingerprint": FP, "version": POLICY["version"]}), flush=True)
    if a.cmd == "policy":
        print(json.dumps(POLICY, ensure_ascii=False, indent=1))
        return 0
    st = json.loads(Path("evo/director/state.json").read_text(encoding="utf-8"))
    if st["champion"]["name"] != "NOVA8-88M-v3-v61":
        print("the champion is not v61 - the policy is sealed on v61, nothing runs")
        return 2
    return {"material": cmd_material, "check": cmd_check, "run": cmd_run}[a.cmd](a.seed)


if __name__ == "__main__":
    raise SystemExit(main())
