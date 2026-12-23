"""
Teaching the core's copy head (nova/core8.py CopyHead) - one way of the director (recipe "copy-head", 5.11).

Only the head learns (the rest of the core is frozen). Material: running web text (data/bulk_v1) and the drive's
recall practice in every practice form, 1:1. Nothing tells the head where to look - it finds by itself where copying
an earlier token helps (experiment 5.11 on v52: text -1.7 % on the judge's dataset set, no ability changed).

    python -m evo.learning.copy_train --init edited.pt --out trained.pt --steps 3000 --lr 1e-3 --seed 1
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

HELP = "vonkajší návrh stavby (blok kopírovania, 5.11); učenie bez vedenia - kam sa pozerať, si hlava našla sama"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bulk-dir", default="data/bulk_v1")
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    import torch.nn.functional as F
    from evo.engine.architecture_factory import build_model
    from evo.learning import drive, retrieval_train, skills
    from nova.tokenizer import NovaTokenizer

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model_state_dict"])
    head = getattr(model, "copy", None)
    if head is None:
        print("the checkpoint has no copy head (recipe copy-head / surgery add_copy first)", flush=True)
        return 2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.float().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(True)
    dataset = Path(json.loads(Path("evo/engine/evo_state.json").read_text(encoding="utf-8"))["best_known"]["dataset"])
    tok = NovaTokenizer.load(str(dataset / "tokenizer.json"))
    mat = retrieval_train.rows_of(drive.build_material(["skills/recall"], "intense", seed=a.seed * 7 + 4711,
                                                       forms=skills.WIDE_FORMS))
    bulk = [np.load(f, mmap_mode="r") for f in sorted(Path(a.bulk_dir).glob("*.npy"))]
    print(f"copy head: {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M parameters, {len(mat)} practice rows, "
          f"{len(bulk)} text files, {a.steps} steps, lr {a.lr} | {HELP}", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    model.train()
    t0 = time.time()
    for step in range(1, a.steps + 1):
        seqs, cuts = [], []
        for s, lang, cut, _ in rng.sample(mat, min(len(mat), a.batch // 2)):
            seqs.append(([tok.lang_id(lang)] + tok.encode(s))[:128])
            cuts.append(None if cut is None else 1 + len(tok.encode(s[:cut])))
        while len(seqs) < a.batch and bulk:
            b = bulk[rng.randrange(len(bulk))]
            if len(b):
                seqs.append([int(v) for v in np.asarray(b[rng.randrange(len(b))])[:128]])
                cuts.append(None)
        T = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), T, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        x = x.to(dev)
        tgt = x[:, 1:].clone()
        tgt[tgt == 0] = -100
        for i, c in enumerate(cuts):
            if c is not None:
                tgt[i, :max(0, c - 1)] = -100
        lp = model(x[:, :-1])[0].float()
        loss = F.nll_loss(lp.reshape(-1, lp.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 1000 == 0:
            print(f"step {step}: loss {loss.item():.4f} | {(time.time() - t0) / 60:.1f} min", flush=True)
    out = {k: v for k, v in ck.items() if k != "optimizer"}
    out["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out["kind"] = "copy_train"
    out["help"] = HELP
    out["copy_train"] = {"steps": a.steps, "lr": a.lr, "seed": a.seed}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"saved {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
