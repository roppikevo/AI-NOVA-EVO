"""
Practice where only a small part of the core learns (drive strategy "package", 6.11).

Low-rank packages (nova/adapters.py, rank 16 on fc_a/fc_b/fc_out/mixer.out) are trained on the practice material
of the weak spots and running web text (1:1); the core itself is frozen, and the packages are added into the weights
at the end - an ordinary checkpoint of the same structure comes out.

Why (6.11, experiment on v53): a whole-core training of the same kind costs the text ~1 % on the judge's dataset set
(the core is saturated on its text and every full update drifts from it); the same practice through packages made
the text BETTER by 1.07 % (dataset 2.8428 -> 2.8124, web 2.5087 -> 2.5079), conflict 0.547 -> 0.593, nothing
significantly worse.

    python -m evo.learning.package_train --init champion.pt --out trained.pt --material data/drive_v1/x[,data/nli_v1]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path


def encode_rows(tok, rows, maxlen: int = 128) -> tuple[list[list[int]], list[int | None]]:
    """Patch 229: the token ids of practice rows (language id first, at most maxlen) and where each one's loss begins
    (the token after the character `cut`; None = the whole row). One place for the trainer and its check."""
    seqs, cuts = [], []
    for s, lang, cut, _ in rows:
        seqs.append(([tok.lang_id(lang)] + tok.encode(s))[:maxlen])
        cuts.append(None if cut is None else 1 + len(tok.encode(s[:cut])))
    return seqs, cuts


def targets(seqs: list[list[int]], cuts: list[int | None]):
    """The input and the next-token targets of a batch: padding (0) and everything before a row's cut is -100."""
    import torch

    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    tgt = x[:, 1:].clone()
    tgt[tgt == 0] = -100
    for i, c in enumerate(cuts):
        if c is not None:
            tgt[i, :max(0, c - 1)] = -100
    return x, tgt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--material", required=True, help="comma list of material dirs (material.jsonl each)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bulk-dir", default="data/bulk_v1")
    ap.add_argument("--pause-at", default="", help="patch 225: comma list of steps - at the first one still ahead, the "
                    "merged weights go to <out>.s<step>.pt, the state to <out>.resume, and the run stops (exit 0)")
    ap.add_argument("--agem-memory", default=None, help="patch 227: a material dir of rows to protect (A-GEM) - a step "
                    "that would raise their loss loses that component (projected on the plane of their gradient)")
    ap.add_argument("--agem-batch", type=int, default=8, help="patch 227: rows of the memory per step")
    ap.add_argument("--last-blocks", type=int, default=0, help="patch 226: packages only on the last N blocks "
                    "(the rest of the trunk frozen and untouched); 0 = every block")
    ap.add_argument("--full-block", type=int, default=-1, help="patch 240: every weight of this one block learns "
                    "(no package), the rest of the core frozen; exclusive with --blocks and --last-blocks")
    ap.add_argument("--blocks", default="", help="patch 237: packages only on these blocks (comma list of indices, "
                    "the rest of the trunk frozen); exclusive with --last-blocks")
    ap.add_argument("--resume", default=None, help="patch 225: go on from a <out>.resume of an earlier pause")
    a = ap.parse_args(argv)
    from evo.engine import brana_170m; brana_170m.guard(a.init)   # patch 251

    import numpy as np
    import torch
    import torch.nn.functional as F
    from evo.engine.architecture_factory import build_model
    from evo.learning import retrieval_train
    from nova import adapters
    from nova.tokenizer import NovaTokenizer

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(ck["config"])
    model.load_state_dict(ck["model_state_dict"])
    model = model.float().to(dev)
    if a.full_block >= 0 and (a.blocks or a.last_blocks):
        print("--full-block with --blocks or --last-blocks", flush=True)
        return 2
    if a.full_block >= 0:                               # patch 240: one whole block learns, nothing else
        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith(f"blocks.{a.full_block}.")
        names = [n_ for n_, p_ in model.named_parameters() if p_.requires_grad]
        if not names:
            print(f"no block {a.full_block}", flush=True)
            return 2
    elif a.blocks and a.last_blocks:
        print("--blocks and --last-blocks together", flush=True)
        return 2
    elif a.blocks:                                        # patch 237: only the named blocks get a package
        only = "|".join(str(int(i)) for i in a.blocks.split(","))
        names = adapters.inject(model, rank=a.rank, targets=rf"\.blocks\.({only})\.(fc_a|fc_b|fc_out|mixer\.out)$")
    elif a.last_blocks:                                 # patch 226: only the last blocks get a package
        nb = len(model.blocks)
        last = "|".join(str(i) for i in range(nb - a.last_blocks, nb))
        names = adapters.inject(model, rank=a.rank, targets=rf"\.blocks\.({last})\.(fc_a|fc_b|fc_out|mixer\.out)$")
    else:
        names = adapters.inject(model, rank=a.rank)
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    dataset = Path(json.loads(Path("evo/engine/evo_state.json").read_text(encoding="utf-8"))["best_known"]["dataset"])
    tok = NovaTokenizer.load(str(dataset / "tokenizer.json"))
    mats = [retrieval_train.rows_of(Path(d)) for d in a.material.split(",") if d and (Path(d) / "material.jsonl").exists()]
    if not mats:
        print(f"no material in {a.material}", flush=True)
        return 2
    n0 = len(mats[0])
    mat = list(mats[0])
    rng = random.Random(a.seed)
    for extra in mats[1:]:                              # every further material at most as much as the first one
        rng.shuffle(extra)
        mat += extra[:n0]
    bulk = [np.load(f, mmap_mode="r") for f in sorted(Path(a.bulk_dir).glob("*.npy"))]
    print(f"packages rank {a.rank} on {len(names)} layers ({sum(p.numel() for p in params) / 1e6:.2f}M trained), "
          f"{len(mat)} practice rows, {len(bulk)} text files, {a.steps} steps, lr {a.lr}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    torch.manual_seed(a.seed)
    mem = retrieval_train.rows_of(Path(a.agem_memory)) if a.agem_memory and (Path(a.agem_memory) / "material.jsonl").exists() else []
    if a.agem_memory and not mem:
        print(f"no A-GEM memory in {a.agem_memory}", flush=True)
        return 2
    agem = {"steps": 0, "projected": 0, "memory_rows": len(mem)}

    def rows_loss(rows):
        """The loss of practice rows only (no text filling): the A-GEM memory's."""
        x, tgt = targets(*encode_rows(tok, rows))
        x, tgt = x.to(dev), tgt.to(dev)
        lp = F.log_softmax(model(x[:, :-1])[0].float(), -1)
        return F.nll_loss(lp.reshape(-1, lp.shape[-1]), tgt.reshape(-1), ignore_index=-100)

    def save_agem():
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(f"{a.out}.agem.json").write_text(json.dumps(agem), encoding="utf-8")
    first = 1
    if a.resume:                                        # patch 225: the same run goes on, nothing restarts
        st = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])           # every parameter and buffer as it was at the pause
        opt.load_state_dict(st["opt"])
        rng.setstate(st["rng"])
        torch.set_rng_state(st["torch_rng"])
        first = st["step"] + 1
        agem.update(st.get("agem") or {})
        print(f"resumed at step {st['step']}", flush=True)
    pauses = sorted(int(x) for x in a.pause_at.split(",") if x.strip() and first <= int(x) < a.steps)
    model.train()
    t0 = time.time()
    for step in range(first, a.steps + 1):
        seqs, cuts = encode_rows(tok, rng.sample(mat, min(len(mat), a.batch // 2)))
        while len(seqs) < a.batch and bulk:
            b = bulk[rng.randrange(len(bulk))]
            if len(b):
                seqs.append([int(v) for v in np.asarray(b[rng.randrange(len(b))])[:128]])
                cuts.append(None)
        x, tgt = targets(seqs, cuts)
        x, tgt = x.to(dev), tgt.to(dev)
        gref = None
        if mem:                                         # patch 227: the gradient of the memory first
            opt.zero_grad(set_to_none=True)
            rows_loss(rng.sample(mem, min(len(mem), a.agem_batch))).backward()
            gref = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
        lp = F.log_softmax(model(x[:, :-1])[0].float(), -1)
        loss = F.nll_loss(lp.reshape(-1, lp.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if gref is not None:                            # a step against the memory loses that component
            g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
            dot = sum(float((u * v).sum()) for u, v in zip(g, gref))
            agem["steps"] += 1
            if dot < 0:
                nn2 = sum(float((v * v).sum()) for v in gref)
                if nn2 > 0:
                    for p, v in zip(params, gref):
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        p.grad.sub_((dot / nn2) * v)
                    agem["projected"] += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step == 1 or step % 1000 == 0:
            print(f"step {step}: loss {loss.item():.4f} | {(time.time() - t0) / 60:.1f} min"
                  + (f" | A-GEM projected {agem['projected']}/{agem['steps']}" if mem else ""), flush=True)
        if pauses and step == pauses[0]:
            mid = {k: v for k, v in ck.items() if k != "optimizer"}
            mid["model_state_dict"] = adapters.merged_state_dict(model)
            mid["kind"] = "package_train"
            mid["package_train"] = {"steps": step, "lr": a.lr, "rank": a.rank, "seed": a.seed, "material": a.material,
                                    "paused_of": a.steps}
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(mid, f"{a.out}.s{step}.pt")
            torch.save({"step": step, "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "opt": opt.state_dict(),
                        "rng": rng.getstate(), "torch_rng": torch.get_rng_state(), "agem": agem}, f"{a.out}.resume")
            if mem:
                save_agem()
            print(f"paused at step {step}: {a.out}.s{step}.pt", flush=True)
            return 0
    out = {k: v for k, v in ck.items() if k != "optimizer"}
    out["model_state_dict"] = adapters.merged_state_dict(model)
    out["kind"] = "package_train"
    if mem:
        out["agem"] = agem
        save_agem()
    out["package_train"] = {"steps": a.steps, "lr": a.lr, "rank": a.rank, "seed": a.seed, "material": a.material,
                            "last_blocks": a.last_blocks, "blocks": a.blocks, "full_block": a.full_block}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"saved {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
