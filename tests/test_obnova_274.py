"""Patch 274: skladač reťaze H6 aj pre hĺbku 2 (otvorená 13.12 23:45) - cesta cez viac pravidiel, overená overovačom."""
import re

from evo.engine import certifikacia as C
from evo.engine import obnova as O

OBS = re.compile(r"\((\d)\)\s*lamp\s+([A-Z])\s+is\s+(on|off)", re.I)
RULE = re.compile(r"if\s+lamp\s+([A-Z])\s+is\s+(on|off),?\s+(?:then\s+)?lamp\s+([A-Z])\s+is\s+(on|off)", re.I)


def fits(it, th):                      # kópia overovača (samooprava.fits)
    facts = [(f[0], bool(f[1])) for f in it["struct"]["facts"]]
    rules = {((a[0], bool(a[1])), (b[0], bool(b[1]))) for a, b in it["struct"]["rules"]}
    obs = list(OBS.finditer(th or ""))
    if len(obs) < 2 or not re.search(r"contradict", th, re.I):
        return False
    k, L, s = int(obs[0].group(1)), obs[0].group(2).upper(), obs[0].group(3).lower() == "on"
    if not (1 <= k <= len(facts) and facts[k - 1] == (L, s)):
        return False
    cur = (L, s)
    for a, b, c, d in RULE.findall(th[obs[0].end():obs[-1].start()]):
        r = ((a.upper(), b.lower() == "on"), (c.upper(), d.lower() == "on"))
        if r not in rules or r[0] != cur:
            return False
        cur = r[1]
    j, L2, s2 = int(obs[-1].group(1)), obs[-1].group(2).upper(), obs[-1].group(3).lower() == "on"
    return 1 <= j <= len(facts) and facts[j - 1] == (L2, s2) and L2 == cur[0] and s2 != cur[1] and j != k


D2 = {"options": ["Lamp A is on and lamp C is on", "Lamp A is on and lamp C is off", "Lamp D is off and lamp E is on",
                  "Lamp A is on and lamp E is on"], "answer": 1,
      "struct": {"rules": [[["A", True], ["B", False]], [["B", False], ["C", True]], [["D", True], ["E", True]]],
                 "facts": [["D", False], ["A", True], ["E", True], ["C", False]]}}


def test_hlbka2_retaz_cez_dve_pravidla():
    k, c, j = O.riesenie_k(D2)
    assert (k, j, len(c)) == (2, 4, 2)
    t = O.retaz(D2)
    assert t.count("by the rule") == 2 and fits(D2, t)


def test_zla_moznost_bez_retaze():
    assert O.retaz({**D2, "answer": 2}) is None


def test_hlbka1_bez_zmeny():
    U1 = {"options": ["Lamp E is off and lamp K is on", "Lamp H is off and lamp K is on", "Lamp D is on and lamp K is on",
                      "Lamp H is off and lamp D is on"], "answer": 2,
          "struct": {"rules": [[["K", True], ["D", False]]], "facts": [["H", False], ["E", False], ["D", True], ["K", True], ["N", False]]}}
    assert O.retaz(U1) == ("(4) lamp K is on; by the rule if lamp K is on, lamp D is off, so lamp D is off; "
                           "(3) lamp D is on - they contradict.")


def test_vzor_hlbky2():
    v = O.vzor_ulohy(D2)
    assert v["zaciatok"] == 2 and v["koniec"] == 4 and v["zaver_stav"] == "on"


def test_sonda_s35():
    r = C.sonda_skladaca_d2()["S35_obnova_skladac_d2"]
    assert r["presla"], r
    assert "S35_obnova_skladac_d2" in C.SONDY
