"""
E1 step 3 (claude/nova-experiment-E1-samostatnost.md): the core writes its own practice from its own mistakes.

1. The core answers tasks of the DIAGNOSTIC sample (reserved items 400-999 - never the exam's 0-399).
2. The ones it got wrong are its evidence; a few of them are shown to it as examples ("tasks I got wrong").
3. It writes new tasks of the same kind (sampling, its own words) - nothing is filled in for it.
4. Every written task goes through the external checker (logic2.check): well-formed, consistent, about the lamps it
   names, not a copy of an example or of a reserved item; the answer is worked out by the solver.
5. Each kept task is recorded with its origin: who wrote it (the core), the examples it saw, the checker's verdict,
   how close it is to the nearest example (a near copy is not counted as its own work).

    python -m evo.learning.selfwrite <checkpoint> --tokenizer T --n 2000 --out data/selfwrite_v1/run1
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import time
from pathlib import Path

from evo.learning import logic2, skills

DIAG_START = 400                 # the diagnostic sample: after the 400 reserved exam items
DIAG_N = 600


def diagnostic_items(kind: str = "chain", n: int = DIAG_N) -> list[dict]:
    return skills.exam_items(kind, n, start=DIAG_START)


def reserved_texts(kind: str = "chain") -> set[str]:
    return {" ".join(it["prompt"].split()) for it in skills.exam_items(kind, 400)}


def wrong_ones(model, tok, items: list[dict], device: str = "cpu") -> list[dict]:
    """The items the core answers wrongly (the same scoring as the exams)."""
    picks = skills.score_options(model, tok, items, device=device)
    return [it for it, p in zip(items, picks) if p != it["answer"]]


START = {"sk": " Ak lampa", "en": " If lamp"}       # the first words of a task: help, recorded with every task


def writing_prompt(examples: list[dict], lang: str) -> str:
    """The core's own wrong tasks with their right answers (so a task and its answer are told apart), then the start
    of a new task. 22.10, 150 tries each on NOVA8-88M-v3-v2: plain 0, with answers 0, with the start 6, with answers
    and the start 22 checked tasks - the core answered instead of writing until both were given."""
    T, A = ("Úloha:", "Odpoveď:") if lang == "sk" else ("Task:", "Answer:")
    head = ("Tieto úlohy som riešila zle. Napíšem si podobné úlohy na cvičenie.\n" if lang == "sk"
            else "I got these tasks wrong. I will write similar tasks to practise.\n")
    body = "".join(f"{T} {e['prompt']}\n{A} {e['options'][e['answer']]}\n" if "options" in e else f"{T} {e['prompt']}\n"
                   for e in examples)
    return head + body + T + START[lang]


def similarity(text: str, examples: list[dict]) -> float:
    return max((difflib.SequenceMatcher(None, text, e["prompt"]).ratio() for e in examples), default=0.0)


def write_one(model, tok, examples: list[dict], lang: str, temperature: float = 0.9, device: str = "cpu") -> str:
    """One task the core writes after seeing the examples (the first line after the start of a task)."""
    from nova.generate import generate

    prompt = writing_prompt(examples, lang)
    text = generate(model, tok, prompt, lang, max_new_tokens=90, temperature=temperature, device=device)
    if text.startswith(prompt):              # generate() returns the prompt + what the core wrote (21.10: the
        text = text[len(prompt):]            # first runs kept the prompt's own header line - nothing passed)
    return (START[lang] + text).strip().split("\n")[0].strip()


def practised_prompts(root: Path = Path("data")) -> set[str]:
    """Every chain task the core has practised on (its own kept tasks and the corrections, data/self_v*): a task it
    writes again from memory is not counted as a task it wrote (the judge's writing measure, 7.11)."""
    out: set[str] = set()
    for f in root.glob("self_v*/*/**/material.jsonl"):
        try:
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("topic") == "chain" and r.get("prompt"):
                        out.add(" ".join(r["prompt"].split()))
        except Exception:
            continue
    return out


def write(model, tok, wrong: list[dict], n: int, seed: int = 0, device: str = "cpu", k_examples: int = 3,
          temperature: float = 0.9, max_tries: int | None = None, own_below: float = 0.8, balance: bool = True) -> dict:
    """Ask the core for n checked tasks. Returns kept tasks, the yield and the origin of every attempt."""
    rng = random.Random(seed)
    avoid = reserved_texts("chain")
    kept, log, seen = [], [], set()
    counts: dict[str, int] = {}
    quota = -(-n * 2 // 5) if balance else n             # no answer more than 40 % of the tasks
    tries = 0
    max_tries = max_tries or n * 20
    while len(kept) < n and tries < max_tries and wrong:
        tries += 1
        lang = rng.choice(["sk", "en"])
        pool = [w for w in wrong if w["lang"] == lang] or wrong
        ex = rng.sample(pool, min(k_examples, len(pool)))
        text = write_one(model, tok, ex, lang, temperature=temperature, device=device)
        avoid_here = avoid | {" ".join(e["prompt"].split()) for e in ex} | seen
        c = logic2.check(text, avoid=avoid_here)
        sim = similarity(text, ex)
        rec = {"try": tries, "lang": lang, "text": text[:300], "examples": [e["seed"] for e in ex],
               "accepted": c is not None, "similarity": round(sim, 3), "author": "core"}
        if c is not None and logic2.trivial(c):     # 7.11 (H-W1): a task with no thinking in it is not practised -
            rec["accepted"] = False                   # it goes to the repair, which gives it a fact of its rules
            rec["trivial"] = logic2.trivial(c)
            c = None
        if c is not None and counts.get(c["answer"], 0) >= quota:
            rec["over_quota"] = c["answer"]           # 22.10: 62 % of the first 600 were "cannot tell" (an unrelated
            c = None                                  # lamp asked) - easy, and the practice did not help
        if c is not None:
            seen.add(c["prompt"])
            counts[c["answer"]] = counts.get(c["answer"], 0) + 1
            c.update(similarity=round(sim, 3), own=sim < own_below, examples=rec["examples"], author="core",
                     help="pokyn + ukážky vlastných chýb (s odpoveďami) z diagnostickej vzorky + začiatok vety; odpoveď vypočítal riešič")
            kept.append(c)
        log.append(rec)
    own = sum(1 for c in kept if c["own"])
    return {"kept": kept, "tries": tries, "yield": round(len(kept) / max(tries, 1), 4),
            "own_share": round(own / max(len(kept), 1), 3), "log": log}


def to_material(kept: list[dict], out: Path) -> Path:
    """The kept tasks as material in the usual form (question, answer on the next line)."""
    out.mkdir(parents=True, exist_ok=True)
    p = out / "material.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps({"lang": c["struct"]["lang"], "prompt": c["prompt"], "text": c["answer_text"],
                                "source": "selfwrite", "topic": "chain", "author": c["author"],
                                "own": c["own"]}, ensure_ascii=False) + "\n")
    return p


CORR = {"sk": ("Môj návrh úlohy:", "Čo bolo zle:", "Opravená úloha:"), "en": ("My draft of a task:", "What was wrong:", "The corrected task:")}


def corrections(log: list[dict], kept: list[dict], limit: int = 2000, avoid: set[str] | None = None) -> list[dict]:
    """6.11 (the Creator: "nechaj ho spraviť, nech to zapíše, potom mu to oprav a pošli"): every refused task the core
    wrote is repaired (logic2.repair) and given back two ways - the pair "my draft -> what was wrong -> the corrected
    task" (it learns to WRITE a good task) and the corrected task with its answer (it learns to solve it). The repair
    is the checker's work, outside help, recorded with every row."""
    avoid = (avoid or set()) | {c["prompt"] for c in kept}
    rows, seen = [], set()
    for rec in log:
        if rec.get("accepted") or rec.get("over_quota") or len(rows) >= 2 * limit:
            continue                                 # 7.11: a valid task refused only by the answer quota needs no repair
        c = logic2.repair(rec.get("text", ""))
        if c is None or c["prompt"] in avoid or c["prompt"] in seen:
            continue
        seen.add(c["prompt"])
        lang = c["struct"]["lang"]
        D, W, F = CORR[lang]
        help_ = "oprava návrhu jadra kontrolórom (logic2.repair) - vonkajšia pomoc; odpoveď vypočítal riešič"
        rows.append({"lang": lang, "prompt": f"{D} {c['draft']}\n{W} {', '.join(c['wrong'])}.", "text": f"{F} {c['prompt']}",
                     "source": "selfwrite-correction", "topic": "chain-writing", "author": "core+checker", "help": help_})
        rows.append({"lang": lang, "prompt": c["prompt"], "text": c["answer_text"], "source": "selfwrite-correction",
                     "topic": "chain", "author": "core+checker", "help": help_})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-tries", type=int, default=0, help="stop after this many written tasks (0: n * 20)")
    ap.add_argument("--corrections", type=int, default=2000, help="at most this many refused tasks repaired and given back")
    args = ap.parse_args(argv)
    from nova.generate import load_checkpoint_model
    from nova.tokenizer import NovaTokenizer

    model, _ = load_checkpoint_model(args.checkpoint)
    model = model.to(args.device).eval()
    tok = NovaTokenizer.load(args.tokenizer)
    t0 = time.time()
    wrong = wrong_ones(model, tok, diagnostic_items(), device=args.device)
    r = write(model, tok, wrong, args.n, seed=args.seed, device=args.device, max_tries=args.max_tries or None)
    out = Path(args.out)
    to_material(r["kept"], out)
    corr = corrections(r["log"], r["kept"], limit=args.corrections, avoid=reserved_texts("chain"))
    (out / "corrections").mkdir(parents=True, exist_ok=True)
    (out / "corrections" / "material.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in corr), encoding="utf-8")
    (out / "origin.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in r["log"]), encoding="utf-8")
    summary = {"wrong_in_diagnostic": len(wrong), "tries": r["tries"], "kept": len(r["kept"]), "yield": r["yield"],
               "own_share": r["own_share"], "hours": round((time.time() - t0) / 3600, 3),
               "answers": {a: sum(1 for c in r["kept"] if c["answer"] == a) for a in ("yes", "no", "open")},
               "corrected": len(corr) // 2,
               # 7.11: the honest measure of its writing - valid tasks (before the answer quota) per task written;
               # "yield" counts only the kept ones and fell with fewer tries left after the quota was full
               "valid_yield": round(sum(1 for x in r["log"] if x.get("accepted")) / max(1, r["tries"]), 4),
               "trivial": sum(1 for x in r["log"] if x.get("trivial"))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
