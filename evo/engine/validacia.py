"""Vrstva 2 - Validácia (patch 253). Automatická náhrada ručnej kontroly „najprv 20 príkladov“ (lekcia z016:
analýza merala formát, nie páku; meranie 2152/2155: nástroj porovnával čísla, nie obsah).

Pred každým počítaným meraním sa nástroj merania overí na 20 úlohách:
  - kanárik:         myslenie, ktoré vedie k správnej odpovedi, musí nástroj uznať aspoň v 18 z 20;
  - kontrolná páka:  to isté myslenie s rozbitou pákou (vedie k nesprávnej možnosti) musí nástroj uznať najviac v 2 z 20.
    Ak rozbitú páku uzná, meria formát myslenia, nie jeho obsah.
Neprejde -> počty z behu neplatia, beh sa neopakuje (šablóna Tvorcu 8.12 17:32, veta Nástroj), zápis do histórie.

Nástroj je funkcia tool(items, thinking_list) -> reťazec "0"/"1" (napr. lampy nočného behu).
"""
from __future__ import annotations

import random
from typing import Callable

N = 20
NEED = 18


def pick(items: list[dict], n: int = N, seed: int = 0) -> list[dict]:
    """Ukážky na validáciu: pevné semienko, mimo počítaných úloh volá volajúci (posiela vlastné ukážky)."""
    r = random.Random(seed)
    idx = sorted(r.sample(range(len(items)), min(n, len(items))))
    return [items[i] for i in idx]


def check(tool: Callable[[list[dict], list[str]], str], items: list[dict],
          gold: Callable[[dict], str], broken: Callable[[dict], str], need: int = NEED) -> dict:
    n = len(items)
    k = tool(items, [gold(it) for it in items])
    p = tool(items, [broken(it) for it in items])
    kanarik, paka = k.count("1"), p.count("1")
    ok_k = kanarik >= need * n / N
    ok_p = paka <= (N - need) * n / N
    return {"n": n, "kanarik": kanarik, "paka": paka, "prah_kanarik": need * n / N,
            "prah_paka": (N - need) * n / N, "kanarik_ok": ok_k, "paka_ok": ok_p, "platny": ok_k and ok_p,
            "preco": ("" if ok_k and ok_p else
                      ("kanárik neuznal správne myslenie; " if not ok_k else "") +
                      ("rozbitá páka prešla - nástroj meria formát, nie obsah" if not ok_p else ""))}


# ------------------------------------------------------------ úlohy s lampami (trieda conflict): orákulum mimo jadra

def _obs(n: int, f) -> str:
    return f"({n}) lamp {f[0]} is {'on' if f[1] else 'off'}"


def _rule(a, b) -> str:
    return f"if lamp {a[0]} is {'on' if a[1] else 'off'}, then lamp {b[0]} is {'on' if b[1] else 'off'}"


def chain(it: dict) -> tuple[int, int, list] | None:
    """Najkratšia reťaz zo štruktúry úlohy (bez jadra): (k, j, pravidlá) - fakt k cez pravidlá odporuje faktu j."""
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    rules = [((a[0], bool(a[1])), (b[0], bool(b[1]))) for a, b in it["struct"]["rules"]]
    best = None
    for k, f in enumerate(facts):
        frontier, seen = [(f, [])], {f}
        while frontier:
            nxt = []
            for cur, path in frontier:
                for j, g in enumerate(facts):
                    if j != k and g[0] == cur[0] and g[1] != cur[1]:
                        if best is None or len(path) < len(best[2]):
                            best = (k + 1, j + 1, path)
                for a, b in rules:
                    if a == cur and b not in seen:
                        seen.add(b)
                        nxt.append((b, path + [(a, b)]))
            frontier = nxt
    return best


def gold(it: dict) -> str:
    c = chain(it)
    if c is None:
        raise ValueError("úloha nemá reťaz")
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    k, j, path = c
    parts = [_obs(k, facts[k - 1])] + [_rule(a, b) for a, b in path] + [_obs(j, facts[j - 1])]
    return "; ".join(parts) + "; so these contradict."


def broken(it: dict) -> str:
    """Rozbitá páka: rovnaký tvar, ale záver je iné, neodporujúce pozorovanie (pravdivo opísané)."""
    c = chain(it)
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    k, j, path = c
    end = path[-1][1] if path else facts[k - 1]
    for jj, g in enumerate(facts, 1):
        if jj not in (k, j) and not (g[0] == end[0] and g[1] != end[1]):
            parts = [_obs(k, facts[k - 1])] + [_rule(a, b) for a, b in path] + [_obs(jj, g)]
            return "; ".join(parts) + "; so these contradict."
    raise ValueError("úloha nemá neodporujúce pozorovanie")


def usable(it: dict) -> bool:
    try:
        return chain(it) is not None and broken(it) is not None
    except (ValueError, KeyError, TypeError):
        return False
