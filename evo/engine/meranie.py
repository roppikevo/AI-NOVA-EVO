"""Časť 1 balíka - Meranie (patch 258). Na fixnej novej sade zapíše len čísla: sada, hĺbka, n, úspešnosť, interval,
p, odtlačok sady, čas. Nepovie „dobré“ ani „zlé“ - verdikt vznikne až z pravidla v pre-commite (historia.decide)."""
from __future__ import annotations

import math

from evo.engine import historia as H

MERANIA = "merania.jsonl"
ZAKAZANE = {"verdikt", "dobre", "zle", "dobry", "zly", "uspech", "zlyhanie", "prijate", "zamietnute", "preco"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def sign_one(up: int, down: int) -> float:
    n = up + down
    return 1.0 if n == 0 else round(sum(math.comb(n, k) for k in range(up, n + 1)) / 2 ** n, 6)


def zapis(beh: str, sada: str, hlbka: str, spravne: int, n: int, up: int | None = None, down: int | None = None) -> dict:
    """up/down = párové zmeny proti základu na tej istej sade (ak sa porovnáva)."""
    rec = {"beh": beh, "sada": sada, "hlbka": hlbka, "n": n, "spravne": spravne,
           "uspesnost": round(spravne / n, 4) if n else 0.0, "interval": wilson(spravne, n), "kedy": H._now()}
    if up is not None:
        rec.update({"up": up, "down": down, "p": sign_one(up, down)})
    rec["id"] = H.fp(rec)
    assert not (set(rec) & ZAKAZANE), "meranie nesmie niesť verdikt"
    return H._append(MERANIA, rec)


def merania() -> dict[str, dict]:
    return {r["id"]: r for r in H._read(MERANIA)}


def vysledok(hlavne_id: str, kontrola_id: str, nastroj_platny: bool) -> dict:
    """Vstup pre verdikt podľa pre-commitu: hlavná trieda (zmeny) a kontrola (strata = stratené úlohy)."""
    m = merania()
    h, k = m[hlavne_id], m[kontrola_id]
    return {"hlavna": {"up": h["up"], "down": h["down"], "p": h["p"]},
            "kontrola": {"strata": k.get("down", 0)}, "nastroj_platny": bool(nastroj_platny),
            "merania": [hlavne_id, kontrola_id]}
