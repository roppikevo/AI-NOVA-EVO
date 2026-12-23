"""Učenie s odmenou - hypotéza H8 cyklu obnovy (patch 286).

Tvorca 20.12.2026 20:57 „mozno bolo by dobre dat jadru nejake odmenovanie. ked sa mu nieco podari aby mal aj odmenu skor
si bude vedome svojho posunu.“, 21:00 „sprav to odmenovanie a ked bude krivka na hranici nahody tak podla toho dostane
hodnotu.“

Jadro na každú úlohu napíše niekoľko vlastných pokusov myslenia (prvý chamtivo, ako pri meraní, ostatné so vzorkovaním).
Každý pokus ohodnotí to isté meranie ako v cykle (mimo jadra): pri protirečení lampy z myslenia, inak výber možnosti po
myslení. Hodnota je voči náhode c = 1 / počet možností:
    správne z vlastného myslenia            1
    správne len výberom (pri logike tip)    0
    zle                                     -c / (1 - c)
takže pri hádaní na úrovni náhody je očakávaná odmena 0 a jadro dostane plus len za to, čo je nad náhodou.
V skupine pokusov jednej úlohy sa učí z výhody (odmena mínus priemer skupiny, delené rozptylom): lepšie pokusy sa
posilnia, horšie oslabia. Skupina, kde majú všetky pokusy rovnakú odmenu, nedáva signál a preskočí sa.
Proti zabúdaniu kotva: vlastné overené reťaze a opakovanie batérie (materiál) + bežný text, ako v package_train.
Učia sa len balíky hodnosti `rank` (nova/adapters.py); na konci sa pripočítajú do váh - vyjde bežný checkpoint.

    python -m evo.learning.odmena --init zaklad.pt --out kopia.pt --ulohy DIR --material DIR[,DIR]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

CAP = 80          # ako myslenie jadra pri meraní (samooprava.CAP)


def nahoda(it: dict) -> float:
    return 1.0 / max(1, len(it["options"]))


def hodnota(it: dict, myslenie: str, vyber: int) -> tuple[float, str]:
    """Odmena jedného pokusu voči náhode (Tvorca 20.12 21:00). Vráti (hodnota, druh)."""
    c = nahoda(it)
    zle = -c / (1.0 - c) if c < 1.0 else 0.0
    ok = vyber == it["answer"]
    if it.get("kind") == "conflict":                 # logika: odpoveď z lámp myslenia, ako meranie cyklu
        from evo.engine import classes as K
        spravne, lampy = K.lamp_read(it, myslenie, ok)
        if lampy:
            return (1.0, "lampy_spravne") if spravne else (zle, "lampy_zle")
        return (0.0, "tip_spravne") if ok else (zle, "tip_zle")
    return (1.0, "spravne") if ok else (zle, "zle")


def vyhody(r: list[float]) -> list[float] | None:
    """Výhoda pokusov v skupine; None = všetky rovnaké (žiadny signál)."""
    n = len(r)
    if n < 2:
        return None
    m = sum(r) / n
    var = sum((x - m) ** 2 for x in r) / n
    if var < 1e-8:
        return None
    s = var ** 0.5
    return [(x - m) / s for x in r]


def ocakavana_pri_nahode(it: dict) -> float:
    """Kontrola pravidla: pri hádaní s pravdepodobnosťou c je očakávaná odmena 0 (pre úlohy bez lámp)."""
    c = nahoda(it)
    return c * 1.0 + (1.0 - c) * (-c / (1.0 - c) if c < 1.0 else 0.0)


def pokusy(model, tok, it: dict, g: int, teplota: float, dev: str, rng_t=None) -> list[tuple[list[int], bool]]:
    """g pokusov myslenia na úlohu: prvý chamtivo (to, čo meria cyklus), ďalšie vzorkované. (tokeny, skončil </think>)."""
    import torch
    from nova.tokenizer import END_THINK_ID, EOS_ID, THINK_ID
    ids = [tok.lang_id(it["lang"])] + tok.encode(it["prompt"] + "\n") + [THINK_ID]
    x = torch.tensor([ids] * g, device=dev)
    toks: list[list[int]] = [[] for _ in range(g)]
    konci = [False] * g
    hotove = [False] * g
    nesie = bool(getattr(model, "carries_state", False))
    with torch.no_grad():
        out = model(x)
        st = out[1] if nesie else None
        logits = (out[0] if isinstance(out, (tuple, list)) else out)[:, -1].float()
        for _ in range(CAP):
            pr = torch.softmax(logits / max(teplota, 1e-4), -1)
            nxt = torch.multinomial(pr, 1, generator=rng_t).squeeze(1) if rng_t is not None else torch.multinomial(pr, 1).squeeze(1)
            nxt[0] = logits[0].argmax()
            for i in range(g):
                if hotove[i]:
                    continue
                t = int(nxt[i])
                if t in (END_THINK_ID, EOS_ID):
                    hotove[i] = konci[i] = True
                else:
                    toks[i].append(t)
            if all(hotove):
                break
            if nesie:
                out, st = model(nxt[:, None], st)
                logits = out[:, -1].float()
            else:
                x = torch.cat([x, nxt[:, None]], dim=1)
                out = model(x)
                logits = (out[0] if isinstance(out, (tuple, list)) else out)[:, -1].float()
    return [(t, k) for t, k in zip(toks, konci)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ulohy", required=True, help="adresár s ulohy.jsonl (úlohy triedy, zapísané v registri sád)")
    ap.add_argument("--material", default="", help="kotva: čiarkou oddelené adresáre s material.jsonl")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skupina", type=int, default=8, help="pokusov na úlohu")
    ap.add_argument("--na-krok", type=int, default=8, help="úloh na krok")
    ap.add_argument("--teplota", type=float, default=0.8)
    ap.add_argument("--kotva", type=float, default=0.5, help="váha straty kotvy (materiál + text)")
    ap.add_argument("--mikro", type=int, default=8, help="sekvencií na jeden spätný prechod")
    ap.add_argument("--limit-min", type=float, default=75.0, help="po tomto čase sa uloží, čo je")
    ap.add_argument("--bulk-dir", default="data/bulk_v1")
    a = ap.parse_args(argv)
    from evo.engine import brana_170m; brana_170m.guard(a.init)

    import numpy as np
    import torch
    import torch.nn.functional as F
    from evo.engine.architecture_factory import build_model
    from evo.learning import retrieval_train, skills
    from evo.learning.package_train import encode_rows, targets
    from nova import adapters
    from nova.tokenizer import END_THINK_ID, THINK_ID, NovaTokenizer

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(ck["config"])
    model.load_state_dict(ck["model_state_dict"])
    model = model.float().to(dev)
    names = adapters.inject(model, rank=a.rank)
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    dataset = Path(json.loads(Path("evo/engine/evo_state.json").read_text(encoding="utf-8"))["best_known"]["dataset"])
    tok = NovaTokenizer.load(str(dataset / "tokenizer.json"))
    ulohy = [json.loads(l) for l in (Path(a.ulohy) / "ulohy.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if not ulohy:
        print(f"žiadne úlohy v {a.ulohy}", flush=True)
        return 2
    mats = []
    for d in [x for x in a.material.split(",") if x]:
        if (Path(d) / "material.jsonl").exists():
            mats += retrieval_train.rows_of(Path(d))
    bulk = [np.load(f, mmap_mode="r") for f in sorted(Path(a.bulk_dir).glob("*.npy"))] if Path(a.bulk_dir).exists() else []
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    rng_t = torch.Generator(device=dev)
    rng_t.manual_seed(a.seed)
    rng.shuffle(ulohy)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    print(f"odmena: balíky hodnosti {a.rank} na {len(names)} vrstvách ({sum(p.numel() for p in params) / 1e6:.2f}M), "
          f"{len(ulohy)} úloh, {a.skupina} pokusov na úlohu, {a.na_krok} úloh na krok, {a.steps} krokov, lr {a.lr}, "
          f"teplota {a.teplota}, kotva {a.kotva} ({len(mats)} riadkov materiálu, {len(bulk)} súborov textu)", flush=True)
    krivka, okno = [], []
    t0, k_ul = time.time(), 0
    krok = 0
    for krok in range(1, a.steps + 1):
        if (time.time() - t0) / 60 > a.limit_min:
            print(f"časový limit {a.limit_min} min po {krok - 1} krokoch", flush=True)
            krok -= 1
            break
        davka = []
        for _ in range(a.na_krok):
            davka.append(ulohy[k_ul % len(ulohy)])
            k_ul += 1
        # 1) pokusy jadra (bez gradientu) a odmena z merania
        model.eval()
        seqs, adv, stat = [], [], {"r": [], "druh": {}, "signal": 0, "chamtivo_ok": 0}
        vsetko = []
        for it in davka:
            po = pokusy(model, tok, it, a.skupina, a.teplota, dev, rng_t)
            vsetko.append((it, po, [tok.decode(t, skip_special=True) for t, _ in po]))
        ctx = [{**it, "prompt": it["prompt"] + "\n<think>" + m + "</think>", "sep": ""} for it, _, ms in vsetko for m in ms]
        vyb_all = skills.score_options(model, tok, ctx, dev, batch=8)   # patch 286b: ako lampy (batch 64 = OOM na karte)
        for n_it, (it, po, mysl) in enumerate(vsetko):
            vyb = vyb_all[n_it * a.skupina:(n_it + 1) * a.skupina]
            hv = [hodnota(it, m, v) for m, v in zip(mysl, vyb)]
            r = [h for h, _ in hv]
            stat["r"] += r
            stat["chamtivo_ok"] += int(r[0] > 0.5)
            for _, dr in hv:
                stat["druh"][dr] = stat["druh"].get(dr, 0) + 1
            A = vyhody(r)
            if A is None:
                continue
            stat["signal"] += 1
            pre = [tok.lang_id(it["lang"])] + tok.encode(it["prompt"] + "\n") + [THINK_ID]
            for (t, konci), av in zip(po, A):
                if abs(av) < 1e-6:
                    continue
                seqs.append((pre + t + ([END_THINK_ID] if konci else []), len(pre)))
                adv.append(av)
        model.train()
        opt.zero_grad(set_to_none=True)
        strata_rl = 0.0
        # 2) gradient odmeny: -výhoda * priemerný log-p vlastných tokenov pokusu
        for s in range(0, len(seqs), a.mikro):
            ch, av = seqs[s:s + a.mikro], adv[s:s + a.mikro]
            T = max(len(q) for q, _ in ch)
            x = torch.zeros(len(ch), T, dtype=torch.long)
            m = torch.zeros(len(ch), T - 1)
            for i, (q, zac) in enumerate(ch):
                x[i, :len(q)] = torch.tensor(q)
                m[i, zac - 1:len(q) - 1] = 1.0
            x, m = x.to(dev), m.to(dev)
            out = model(x[:, :-1])
            lp = F.log_softmax((out[0] if isinstance(out, (tuple, list)) else out).float(), -1)
            tlp = lp.gather(2, x[:, 1:, None]).squeeze(2)
            na_seq = (tlp * m).sum(1) / m.sum(1).clamp(min=1.0)
            loss = -(torch.tensor(av, device=dev) * na_seq).sum() / max(1, len(seqs))
            loss.backward()
            strata_rl += float(loss.detach())
            del out, lp, tlp, loss
        # 3) kotva proti zabúdaniu: materiál + text
        strata_k = 0.0
        if a.kotva > 0 and (mats or bulk):
            rows = rng.sample(mats, min(len(mats), 8)) if mats else []
            sq, cu = encode_rows(tok, rows) if rows else ([], [])
            while len(sq) < 16 and bulk:
                b = bulk[rng.randrange(len(bulk))]
                if len(b):
                    sq.append([int(v) for v in np.asarray(b[rng.randrange(len(b))])[:128]])
                    cu.append(None)
            if sq:
                x, tgt = targets(sq, cu)
                x, tgt = x.to(dev), tgt.to(dev)
                lp = F.log_softmax(model(x[:, :-1])[0].float(), -1)
                lk = F.nll_loss(lp.reshape(-1, lp.shape[-1]), tgt.reshape(-1), ignore_index=-100)
                (a.kotva * lk).backward()
                strata_k = float(lk.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        n = len(stat["r"])
        rec = {"krok": krok, "odmena": round(sum(stat["r"]) / n, 4), "chamtivo_spravne": stat["chamtivo_ok"] / len(davka),
               "signal": stat["signal"], "druh": stat["druh"], "rl": round(strata_rl, 4), "kotva": round(strata_k, 4)}
        krivka.append(rec)
        okno.append(rec)
        if krok == 1 or krok % 25 == 0:
            o = okno
            print(f"step {krok}: odmena {sum(x['odmena'] for x in o) / len(o):+.3f} (0 = náhoda) | chamtivo z myslenia "
                  f"{100 * sum(x['chamtivo_spravne'] for x in o) / len(o):.1f} % | skupín so signálom "
                  f"{sum(x['signal'] for x in o)}/{len(o) * a.na_krok} | kotva {strata_k:.3f} | {(time.time() - t0) / 60:.1f} min",
                  flush=True)
            okno = []
    out = {k: v for k, v in ck.items() if k != "optimizer"}
    out["model_state_dict"] = adapters.merged_state_dict(model)
    out["kind"] = "odmena"
    out["odmena"] = {"steps": krok, "lr": a.lr, "rank": a.rank, "seed": a.seed, "skupina": a.skupina, "na_krok": a.na_krok,
                     "teplota": a.teplota, "kotva": a.kotva, "ulohy": a.ulohy, "material": a.material}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{a.out}.odmena.json").write_text(json.dumps(krivka, ensure_ascii=False), encoding="utf-8")
    if krivka:
        z, k = krivka[:25], krivka[-25:]
        print(f"krivka odmeny: začiatok {sum(x['odmena'] for x in z) / len(z):+.3f} -> koniec {sum(x['odmena'] for x in k) / len(k):+.3f} "
              f"(chamtivo {100 * sum(x['chamtivo_spravne'] for x in z) / len(z):.1f} % -> {100 * sum(x['chamtivo_spravne'] for x in k) / len(k):.1f} %)",
              flush=True)
    torch.save(out, a.out)
    print(f"saved {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
