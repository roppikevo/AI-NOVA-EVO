"""Patch 268 (Tvorca 13.12 08:02 „Zacni postupne vsetko.“; bod 4 poslania): cielené vyhľadávanie podľa vzoru chýb."""
import re

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O
from evo.engine import plan as P

VOLNE = (lambda: (object(), ""))
CERT_OK = (lambda: [])
VAL_OK = (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})

U1 = {"prompt": "Always: If lamp K is on, lamp D is off. Observations: (1) Lamp H is off. (2) Lamp E is off. (3) Lamp D is on. "
                "(4) Lamp K is on. (5) Lamp N is off. Which two observations cannot both be true?",
      "options": ["Lamp E is off and lamp K is on", "Lamp H is off and lamp K is on", "Lamp D is on and lamp K is on",
                  "Lamp H is off and lamp D is on"], "answer": 2, "lang": "en",
      "struct": {"rules": [[["K", True], ["D", False]]], "facts": [["H", False], ["E", False], ["D", True], ["K", True], ["N", False]]}}
U2 = {"prompt": "Always: If lamp D is on, lamp P is off. If lamp K is on, lamp G is off. Observations: (1) Lamp D is on. "
                "(2) Lamp P is on. (3) Lamp G is off. (4) Lamp K is on. Which two observations cannot both be true?",
      "options": ["Lamp D is on and lamp G is off", "Lamp P is on and lamp G is off", "Lamp D is on and lamp K is on",
                  "Lamp D is on and lamp P is on"], "answer": 3, "lang": "en",
      "struct": {"rules": [[["D", True], ["P", False]], [["K", True], ["G", False]]], "facts": [["D", True], ["P", True], ["G", False], ["K", True]]}}

OBS = re.compile(r"\((\d)\)\s*lamp\s+([A-Z])\s+is\s+(on|off)", re.I)
RULE = re.compile(r"if\s+lamp\s+([A-Z])\s+is\s+(on|off),?\s+(?:then\s+)?lamp\s+([A-Z])\s+is\s+(on|off)", re.I)


def fits(it, th):                      # kópia overovača (samooprava.fits) - test nesmie potrebovať model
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


def test_riesenie_a_retaz_overi_overovac():
    assert O.riesenie(U1) == (4, (("K", True), ("D", False)), 3)
    assert O.retaz(U1) == "(4) lamp K is on; by the rule if lamp K is on, lamp D is off, so lamp D is off; (3) lamp D is on - they contradict."
    assert fits(U1, O.retaz(U1)) and fits(U2, O.retaz(U2))
    assert O.riesenie(U2)[0] == 1 and O.riesenie(U2)[2] == 2


def test_retaz_len_pre_spravnu_moznost():
    zle = {**U2, "answer": 0}               # možnosť bez dvojice v rozpore -> žiadna reťaz
    assert O.retaz(zle) is None


def test_vzor_ulohy():
    v = O.vzor_ulohy(U1)
    assert v["zaciatok"] == 4 and v["koniec"] == 3 and v["poradie"] == "zaciatok_neskor" and v["pozorovania"] == 5


def test_vyber_vzoru_vyznamny_a_sum():
    zaz = [({"zaciatok": 4, "poradie": "a"}, i % 2 == 0) for i in range(100)]           # 50 % chýb pri zaciatok=4
    zaz += [({"zaciatok": 1, "poradie": "a"}, i % 10 != 0) for i in range(400)]       # 10 % chýb inde
    v = O.vyber_vzoru(zaz)
    assert v["vzory"][0]["vzor"] == "zaciatok=4" and v["vzory"][0]["chyby"] == 50
    rovno = [({"zaciatok": i % 4 + 1}, i % 7 != 0) for i in range(500)]                 # bez vzoru
    assert O.vyber_vzoru(rovno)["vzory"] == []
    male = [({"zaciatok": 9}, False) for _ in range(10)] + [({"zaciatok": 1}, True) for _ in range(300)]
    assert O.vyber_vzoru(male)["vzory"] == []                                            # pod min_n sa nevyberá


def test_sedi_vzor():
    assert O.sedi_vzor(U1, [{"vzor": "zaciatok=4"}]) and not O.sedi_vzor(U1, [{"vzor": "zaciatok=1"}])
    assert O.sedi_vzor(U1, [{"vzor": "poradie=zaciatok_neskor"}])


@pytest.fixture
def svet(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    monkeypatch.setattr(H, "CERTIFIKAT_KONTROLA", False)
    monkeypatch.setattr(P, "OUTBOX", tmp_path / "outbox")
    for k in ("DIR", "STOP", "RECIPES", "CHALLENGERS", "KMEN_RETAZE"):
        monkeypatch.setattr(O, k, getattr(O, k))
    monkeypatch.setattr(O, "DIR", tmp_path / "obnova")             # patch 271: nikdy nie skutočný kola.jsonl
    monkeypatch.setattr(O, "STOP", tmp_path / "STOP_OBNOVA")
    H.seed_closed()
    H.reopen(H.OTAZKA_170M, "test")
    return tmp_path


def _zavri_okrem(zid, nech):
    for h in O.KATALOG:
        if h["id"] != nech:
            H._append(H.ROZ, {"otazka": O.otazka(zid, h["id"]), "stav": "zavreta", "kto": "dohlad", "preco": "t", "kedy": H._now()})


def test_h6_trenuje_s_materialom_vzoru(svet):
    ops, vol = C.nahradny_svet(svet, zisk=0, n_vzor=9)
    mats = {}
    t = ops["trening"]
    ops["trening"] = lambda z, out, m, h: (mats.setdefault(h["id"], list(m)), t(z, out, m, h))[1]
    _zavri_okrem("kmen", "H6-vzor")
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["otazka"] == "obnova:kmen:H6-vzor" and any("vzor-d1f1" in m for m in mats["H6-vzor"])
    mv = [k for k in O.kola() if k.get("udalost") == "material_vzoru"][0]
    assert mv["n"] == 9 and mv["povod"]["licencia"] and mv["vzory"]


def test_h6_bez_vzoru_zavrie_bez_treningu(svet):
    ops, vol = C.nahradny_svet(svet, n_vzor=0)
    _zavri_okrem("kmen", "H6-vzor")
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] == "zlyhanie" and "obnova:kmen:H6-vzor" in H.closed()
    assert not any(v.startswith("trening") for v in vol)
    assert O.dalsia_uloha(O.stav())[1] == ("d1", 0)                                  # pokračuje ďalšou triedou


def test_sonda_s30():
    r = C.sonda_vzoru()["S30_obnova_vzor"]
    assert r["presla"], r
    assert "S30_obnova_vzor" in C.SONDY
