"""
Teaching the core's lookup block (nova/core8.py Retrieval) to look up what it has read - one way of the director
(recipe "memory-lookup", 4.11; the Creator agreed to put the block into the core and to let the director train it).

Only the block learns (the rest of the core is frozen, so every other ability stays as it was except for what the
block adds). Material: recall practice of the drive (verified by construction, never an exam item) and running
web text (data/bulk_v1) half and half; a recall row is learned from its answer only.

HELP, logged separately (not the core's own work): the guided attention. On a recall row the lookup of the first
answer piece is taught to look at the asked box number (aux = -log w[answer, box]). It is outside help, from the
probes of 3.11-4.11 (recall/new-rep 0.32 -> 0.725 with it; without it the block learned nothing usable).

    python -m evo.learning.retrieval_train --init edited.pt --out trained.pt --steps 4000 --lr 1e-3 --seed 1
    python -m evo.learning.retrieval_train --init champion.pt --out t.pt --steps 2000 --lr 2e-4 --forms wide

4.11 evening (the Creator: "ok sprav to"): the block of v44 finds the fact when asked as in practice (recall/new
0.30 -> 0.695) but not in an unknown way of asking (recall/form 0.32). A fresh block trained on all the ways at
once (experiment ret3) learned nothing and hurt other abilities; here the WORKING block is trained further, gently
(lr 2e-4, 2000 steps), on the other ways of asking too (never the exam's form 1).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

HELP = "vonkajšia pomoc: vedenie pozornosti modulu vyhľadávania na pýtané číslo skrinky (4.11), nie vlastná práca jadra"
FACT = {"sk": re.compile(r"V skrinke (\d+) je ([^.]+)\."), "en": re.compile(r"Box (\d+) holds ([^.]+)\.")}
ASK = {"sk": re.compile(r"Čo je v skrinke (\d+)\?"), "en": re.compile(r"What is in box (\d+)\?")}


def rows_of(material: Path) -> list[tuple[str, str, int | None, int | None]]:
    """(text, language, char end of the prompt or None, char end of the asked box number or None)."""
    out = []
    for line in (material / "material.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        s = (r["prompt"] + "\n" + r["text"]) if r.get("prompt") else r.get("text")
        if not s:
            continue
        lang = r.get("lang", "en")
        cut = box = None
        if r.get("topic") == "recall":
            if r.get("prompt"):
                cut = len(r["prompt"] + "\n")
            else:                                         # other forms: the whole line, the answer is what it ends with
                from evo.learning import skills
                end = s.rstrip()
                things = [x for x in skills.THINGS + skills.THINGS_EN if end.endswith(x)]
                if not things:
                    continue
                cut = len(end) - len(max(things, key=len))
            head = s[:cut]
            fs = list(FACT.get(lang, FACT["en"]).finditer(head))
            a = ASK.get(lang, ASK["en"]).search(head)
            nums = [int(f.group(1)) for f in fs]
            if a and int(a.group(1)) in nums:
                box = fs[nums.index(int(a.group(1)))].end(1)
        if r.get("loss_from") is not None:                # patch 229: the loss only from this character on
            cut = int(r["loss_from"])
        out.append((s, lang, cut, box))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--aux", type=float, default=1.0, help="weight of the guided attention (0 = none)")
    ap.add_argument("--bulk-dir", default="data/bulk_v1")
    ap.add_argument("--keep", type=float, default=0.0,
                    help="weight of keeping the block's earlier output where it is not asked (KL to its start)")
    ap.add_argument("--qbias-lr", type=float, default=0.0, help="own learning rate of the query window weights")
    ap.add_argument("--forms", default="train", choices=["train", "wide"],
                    help="wide: the practice also in the other ways of asking (never the exam's form 1)")
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    import torch.nn.functional as F
    from evo.engine.architecture_factory import build_model
    from evo.learning import drive
    from nova.tokenizer import NovaTokenizer

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model_state_dict"])
    ret = getattr(model, "ret", None)
    if ret is None:
        print("the checkpoint has no lookup block (recipe memory-lookup / surgery add_retrieval first)", flush=True)
        return 2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.float().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in ret.parameters():
        p.requires_grad_(True)
    dataset = Path(json.loads(Path("evo/engine/evo_state.json").read_text(encoding="utf-8"))["best_known"]["dataset"])
    tok = NovaTokenizer.load(str(dataset / "tokenizer.json"))
    from evo.learning import skills
    forms = skills.WIDE_FORMS if a.forms == "wide" else None
    mat = rows_of(drive.build_material(["skills/recall"], "intense", seed=a.seed * 7 + 4711, forms=forms))
    bulk = [np.load(f, mmap_mode="r") for f in sorted(Path(a.bulk_dir).glob("*.npy"))]
    print(f"lookup after block {model.ret_layer}: {sum(p.numel() for p in ret.parameters()) / 1e6:.2f}M parameters, "
          f"{len(mat)} practice rows, {len(bulk)} text files, {a.steps} steps, lr {a.lr}, aux {a.aux} | help: {HELP}", flush=True)
    import copy
    start_ret = copy.deepcopy(ret).eval() if a.keep > 0 else None       # the block as it started (for --keep)
    if start_ret is not None:
        for p in start_ret.parameters():
            p.requires_grad_(False)
    qb = [p for n, p in ret.named_parameters() if n == "qbias"]
    rest = [p for n, p in ret.named_parameters() if n != "qbias"]
    groups = [{"params": rest}] + ([{"params": qb, "lr": a.qbias_lr or a.lr, "weight_decay": 0.0}] if qb else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    model.train()
    t0 = time.time()
    W = ret.wv
    for step in range(1, a.steps + 1):
        seqs, cuts, boxes = [], [], []
        for s, lang, cut, box in rng.sample(mat, min(len(mat), a.batch // 2)):
            seqs.append(([tok.lang_id(lang)] + tok.encode(s))[:128])
            cuts.append(None if cut is None else 1 + len(tok.encode(s[:cut])))
            boxes.append(None if box is None else len(tok.encode(s[:box])))
        while len(seqs) < a.batch and bulk:
            b = bulk[rng.randrange(len(bulk))]
            if len(b):
                seqs.append([int(v) for v in np.asarray(b[rng.randrange(len(b))])[:128]])
                cuts.append(None)
                boxes.append(None)
        T = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), T, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        x = x.to(dev)
        tgt = x[:, 1:].clone()
        tgt[tgt == 0] = -100
        for i, c in enumerate(cuts):
            if c is not None:
                tgt[i, :max(0, c - 1)] = -100            # a recall row is learned from its answer only
        lg = model(x[:, :-1])[0].float()
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        w = getattr(ret, "last_w", None)
        if start_ret is not None:
            # 4.11 night (win_exp): training the block alone made chain/new 0.81 -> 0.43, arith 0.96 -> 0.74 - it
            # started to answer where nothing is asked. Where no answer is learned, it keeps its earlier output
            live = model.ret
            with torch.no_grad():
                model.ret = start_ret
                ref = model(x[:, :-1])[0].float()
                model.ret = live
            keep = torch.ones_like(tgt, dtype=torch.bool)
            for i, c in enumerate(cuts):
                if c is not None:
                    keep[i, max(0, c - 1):] = False      # the answer of a recall row is learned, not kept
            keep &= x[:, 1:] != 0
            if keep.any():
                kl = F.kl_div(F.log_softmax(lg[keep], -1), F.log_softmax(ref[keep], -1), log_target=True, reduction="batchmean")
                loss = loss + a.keep * kl
        aux, na = 0.0, 0
        if a.aux > 0 and w is not None:
            for i, (c, b) in enumerate(zip(cuts, boxes)):
                if c is not None and b is not None and c - 1 < w.shape[1] and b + W < c - 1:
                    aux = aux - torch.log(w[i, c - 1, b] + 1e-6)
                    na += 1
        if na:
            loss = loss + a.aux * aux / na
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ret.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 1000 == 0:
            print(f"step {step}: loss {float(loss):.4f} | {(time.time() - t0) / 60:.1f} min", flush=True)
    out = {k: v for k, v in ck.items() if k != "optimizer"}
    out["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out["kind"] = "retrieval_train"
    out["help"] = HELP
    out["retrieval_train"] = {"steps": a.steps, "lr": a.lr, "aux": a.aux, "seed": a.seed, "forms": a.forms,
                              "keep": a.keep, "qbias_lr": a.qbias_lr}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"saved {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
