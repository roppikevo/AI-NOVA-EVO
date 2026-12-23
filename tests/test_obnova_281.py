"""Patch 281 (Tvorca 17.12 07:52 „Navrhujem zasobaren a vyhradit mu pamet aj kartu. Navrhujem 50 hypotez. A tie sa
dostanu do ucenia. Treba zapojit aj logiku matematiku aprogramovanie.“): triedy matematiky a programovania, hypotézy
učiteľa Qwen4 zo zásobárne. Testy nikdy nepíšu do skutočného evo/director/obnova (patch 271)."""
import json
import tempfile
from pathlib import Path

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import oblasti as OB
from evo.engine import obnova as O
from evo.engine import qwen4_banka as Q


@pytest.fixture
def svet():
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX, Q.BANKA, Q.LOG)
    with C.docasna_historia(), tempfile.TemporaryDirectory() as d:
        PL.OUTBOX = Path(d) / "outbox"
        H.reopen(H.OTAZKA_170M, "test")
        ops, vol = C.nahradny_svet(Path(d), zisk=0)
        O.BANKA = Q.BANKA = O.RECIPES / "qwen4-banka"
        Q.LOG = Path(d) / "banka.log"
        try:
            yield Path(d), ops, vol
        finally:
            O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX, Q.BANKA, Q.LOG = stare


def _otvor_oblasti():
    H._append(H.ROZ, {"otazka": O.OTAZKA_OBLASTI, "stav": "otvorena", "kto": "tvorca", "preco": "test", "kedy": H._now()})


def _banka(hy_oblasti=(("Q4-L01", "logika"), ("Q4-M01", "mat"), ("Q4-P01", "prog")), riadkov=1):
    hy = []
    for hid, ob in hy_oblasti:
        m = O.BANKA / hid
        m.mkdir(parents=True, exist_ok=True)
        (m / "material.jsonl").write_text('{"prompt": "p", "text": "t"}\n' * riadkov, encoding="utf-8")
        hy.append({"id": hid, "zmena": "material", "qwen4": True, "oblast": ob, "steps": 6000, "lr": 5e-5, "rank": 16,
                   "material": str(m), "popis": "test"})
    O.BANKA.mkdir(parents=True, exist_ok=True)
    (O.BANKA / "hypotezy.json").write_text(json.dumps(hy), encoding="utf-8")
    return hy


# ------------------------------------------------------------------------------------------------ generátory

@pytest.mark.parametrize("ob,f", OB.TRIEDY)
def test_overovac_zo_zadania_suhlasi_s_generatorom_a_odmieta_zlu_odpoved(ob, f):
    its = [OB.item(ob, 123_000 + i, f) for i in range(500)]
    assert all(OB.over(i) for i in its)
    assert not any(OB.over({**i, "answer": (i["answer"] + 1) % 4}) for i in its)
    assert all(len(i["options"]) == 4 and len(set(i["options"])) == 4 for i in its)
    assert all(i["prompt"].startswith("Question: ") == (f == 1) for i in its)
    assert {i["feat"]["typ"] for i in its} == set(OB.TYPY[ob])


def test_overovac_pocita_zo_zadania_nie_zo_struktury():
    assert OB.mat_over("What is 3 + 4 * 5?") == 23
    assert OB.mat_over("Continue the sequence: 7, 4, 1, -2, ?") == -5
    assert OB.mat_over("Continue the sequence: 3, 6, 12, 24, ?") == 48
    assert OB.mat_over("If 7 * x = 42, what is x?") == 6
    assert OB.mat_over("What is the remainder when 100 is divided by 7?") == 2
    assert OB.prog_over("x = 2\nprint(x * 3)" + OB.PROG_OTAZKA) == 6


def test_zakazany_program_sa_nespusti():
    assert OB.prog_spusti("import os\nprint(1)") is None
    assert OB.prog_spusti("open('x')\nprint(1)") is None
    assert OB.prog_spusti("print(__import__('os'))") is None


def test_nova_sada_vynecha_videne_a_duplicity():
    prve = OB.fresh_set("mat", 0, 50, 5_000, set())
    seen = {OB.hash_ulohy(i["prompt"]) for i in prve[:25]}
    druhe = OB.fresh_set("mat", 0, 50, 5_000, {prve[25]["prompt"]}, seen)
    p = [i["prompt"] for i in druhe]
    assert len(p) == len(set(p)) == 50
    assert not {i["prompt"] for i in prve[:26]} & set(p)


def test_priestor_uloh_je_dost_velky():
    for ob in OB.OBLASTI:
        assert len({OB.item(ob, s)["prompt"] for s in range(6000)}) > 5000


# ------------------------------------------------------------------------------------------------ cyklus

def test_triedy_oblasti_su_v_cykle_az_po_otvoreni(svet):
    assert not set(OB.TRIEDY) & set(O.aktivne_triedy())
    st = {"zaklad": O.KMEN, "diag_zaklad": O.KMEN,
          "diag": {"d1/forma1": {"spravne": 1, "n": 2}, "d1/forma0": {"spravne": 1, "n": 2}}}
    assert O.diag_aktualna(st)
    H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca", "preco": "test", "kedy": H._now()})
    assert O.diag_aktualna(st)                  # hĺbka 2 doteraz novú diagnostiku nevynucovala - ostáva tak
    _otvor_oblasti()
    assert set(OB.TRIEDY) <= set(O.aktivne_triedy())
    assert not O.diag_aktualna(st)              # stará diagnostika nepokrýva oblasti -> nová


def test_hypotezy_ucitela_len_so_zapecatenym_odtlackom(svet):
    hy = _banka()
    assert O.katalog_q4() == []
    H.predpis(O.KATALOG_Q4, {"odtlacok": H.fp(hy), "n": 3}, "test")
    assert [h["id"] for h in O.katalog_q4()] == ["Q4-L01", "Q4-M01", "Q4-P01"]
    (O.BANKA / "hypotezy.json").write_text(json.dumps(hy[:2]), encoding="utf-8")
    assert O.katalog_q4() == []


def test_prazdny_material_ucitela_nie_je_v_katalogu(svet):
    hy = _banka(riadkov=0)
    H.predpis(O.KATALOG_Q4, {"odtlacok": H.fp(hy), "n": 3}, "test")
    assert O.katalog_q4() == []


def test_poradie_h5_h6_potom_ucitel_potom_ostatne_a_len_vlastna_oblast(svet):
    hy = _banka()
    H.predpis(O.KATALOG_Q4, {"odtlacok": H.fp(hy), "n": 3}, "test")
    H.predpis(O.PORADIE_Q4, {"pred": ["H5-chyby", "H6-vzor"]}, "test")
    st = {"zaklad": O.KMEN, "zaklad_id": "kmen"}
    d2 = [h["id"] for h in O.poradie_katalogu(st, ("d2", 0))]
    assert d2[:3] == ["H5-chyby", "H6-vzor", "Q4-L01"] and "Q4-M01" not in d2 and "Q4-P01" not in d2
    mat = [h["id"] for h in O.poradie_katalogu(st, ("mat", 1))]
    assert mat == ["Q4-M01", "H1-opakovanie", "H2-lr", "H3-kroky", "H4-hodnost"]
    prog = [h["id"] for h in O.poradie_katalogu(st, ("prog", 0))]
    assert prog[0] == "Q4-P01" and "H5-chyby" not in prog
    d1 = [h["id"] for h in O.poradie_katalogu(st, ("d1", 1))]
    assert not [x for x in d1 if x.startswith("Q4-")]


def test_kolo_na_matematike_prida_material_ucitela_a_zapise_pomoc_oddelene(svet):
    d, ops, vol = svet
    _otvor_oblasti()
    hy = _banka()
    H.predpis(O.KATALOG_Q4, {"odtlacok": H.fp(hy), "n": 3}, "test")
    H.predpis(O.PORADIE_Q4, {"pred": ["H5-chyby", "H6-vzor"]}, "test")
    ops["diagnostika"] = lambda z, dev: {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                                         "mat/forma1": {"spravne": 40, "n": 150}, "mat/forma0": {"spravne": 60, "n": 150},
                                         "prog/forma1": {"spravne": 45, "n": 150}, "prog/forma0": {"spravne": 50, "n": 150}}
    mats = {}
    t = ops["trening"]
    ops["trening"] = lambda zk, out, m, h, t=t: (mats.setdefault(h["id"], list(m)), t(zk, out, m, h))[1]
    ok = (lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
    r = O.kolo(ops, *ok, "cpu")
    assert r["otazka"] == "obnova:kmen:Q4-M01" and r["stav"] == "zlyhanie"
    ev = [k for k in O.kola() if k.get("udalost") == "material_ucitela"]
    assert len(ev) == 1 and ev[0]["hypoteza"] == "Q4-M01" and "nie je to vlastná práca jadra" in ev[0]["pomoc"]
    assert any(m.endswith("Q4-M01") for m in mats["Q4-M01"])
    assert any("učiteľa" in json.dumps(p, ensure_ascii=False) for p in H._read(H.PRE) if "Q4-M01" in json.dumps(p))
    r2 = O.kolo(ops, *ok, "cpu")
    assert r2["otazka"] == "obnova:kmen:H1-opakovanie"           # vyvrátená hypotéza učiteľa sa neopakuje


def test_lampy_oblasti_pocitaju_vyber_po_mysleni(monkeypatch):
    from evo.learning import skills
    its = [OB.item("mat", 9_000 + i) for i in range(6)]
    monkeypatch.setattr(skills, "score_options", lambda m, t, ctx, dev, batch=8: [
        it["answer"] if n % 2 == 0 else (it["answer"] + 1) % 4 for n, it in enumerate(ctx)])
    seen = []
    core = (lambda it, pre="": seen.append(it["prompt"]) or "2 + 2 = 4", None, None)
    assert OB.lampy("x.pt", its, "cpu", core=core) == "101010"
    assert seen == [i["prompt"] for i in its]


def test_lampy_cyklu_posielaju_ulohy_oblasti_do_oblasti(monkeypatch):
    monkeypatch.setattr(OB, "lampy", lambda path, items, device="cuda", core=None: "1" * len(items))
    assert O.lampy("x.pt", [OB.item("prog", 1)] * 3, "cpu") == "111"


# ------------------------------------------------------------------------------------------------ zásobáreň

DOBRA = {"slabina": "vyraz forma1 is 30 %", "pricina": "precedence is ignored", "zmena": "worked precedence examples",
         "ocakava": "mat/forma1 gains more than it loses", "vyvrati": "no significant gain on 600 tasks",
         "typy": ["vyraz"], "formy": [0, 1, 5], "styl": "kratky", "n": 300, "steps": 6000, "lr": 5e-5, "rank": 16}


def test_platna_hypoteza_a_odmietnutia():
    assert Q.platna("mat", DOBRA) == []
    assert "typy" in Q.platna("mat", {**DOBRA, "typy": ["cyklus"]})
    assert "n" in Q.platna("mat", {**DOBRA, "n": 5000})
    assert "recept" in Q.platna("mat", {**DOBRA, "lr": 1e-2})
    assert "chýba vyvrati" in Q.platna("mat", {**DOBRA, "vyvrati": ""})
    assert Q.platna("logika", {**DOBRA, "typy": ["pravidla=4"], "formy": [0, 1]}) == []
    assert "formy" in Q.platna("logika", {**DOBRA, "typy": ["pravidla=4"], "formy": [5]})


def test_navrhy_bez_duplicit_a_bez_neplatnych(svet):
    odp = [json.dumps([DOBRA, DOBRA, {**DOBRA, "n": 99999}, {**DOBRA, "styl": "podrobny"}]),
           "nie je json", json.dumps([{**DOBRA, "rank": 8}, {**DOBRA, "steps": 12000}])]
    it = iter(odp)
    hs = Q.navrhni("mat", 3, {"mat": {}}, ask_fn=lambda m, **k: next(it), pokusov=5)
    assert len(hs) == 3 and len({Q.podpis(h) for h in hs}) == 3


def test_overenie_riesenia_ucitela():
    it = OB.item("mat", 1, 0, "vyraz")
    spravna = it["options"][it["answer"]]
    assert Q.over_riesenie("mat", it, f"result is {spravna}", spravna, len) is None
    assert Q.over_riesenie("mat", it, f"result is {spravna}", it["options"][(it["answer"] + 1) % 4], len) == "odpoveď"
    assert Q.over_riesenie("mat", it, f"2 + 2 = 5; so {spravna}", spravna, len) == "medzivýpočet"
    assert Q.over_riesenie("mat", it, "it is the answer", spravna, len) == "výsledok v myslení"
    assert Q.over_riesenie("mat", it, "x" * 200 + spravna, spravna, len) == "dĺžka"
    assert Q.aritmetika_sedi("8 * 11 = 88; 88 - 80 = 8; 10 % 3 = 1") and not Q.aritmetika_sedi("3 - 5 = 2")


def test_material_ucitela_len_overene_a_oznacene(svet):
    def ucitel(msg, **k):
        p = msg[-1]["content"].split("\nOptions:")[0]
        r = OB.mat_over(p)
        return f"REASONING: the value is {r}\nANSWER: {r}" if r % 3 else f"REASONING: 2 + 2 = 5 so {r}\nANSWER: {r}"
    h = {**DOBRA, "typy": ["rovnica", "zvysok"], "n": 40}
    pool = {}
    rows = Q.material_hypotezy("mat", h, "Q4-M99", pool, set(), set(), ask_fn=ucitel, limit_s=120)
    assert len(rows) == 40 and all(r["source"] == "qwen4-ucitel" for r in rows)
    assert all(OB.over(r["_it"]) and r["_it"]["feat"]["typ"] in ("rovnica", "zvysok") for r in rows)
    assert all(r["text"].endswith("</think>" + r["_it"]["options"][r["_it"]["answer"]]) for r in rows)
    assert all("2 + 2 = 5" not in r["text"] for r in rows)
    out = Q.zapis_banku([{**h, "id": "Q4-M99", "oblast": "mat"}], {"Q4-M99": rows})
    assert out[0]["n_material"] == 40 and out[0]["qwen4"] and out[0]["predpoklad"]["vyvrati"]
    riadky = (Q.BANKA / "Q4-M99" / "material.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(riadky) == 40 and "_it" not in riadky[0]
    seen = H.seen_items()
    assert all(H.item_hash(r["_it"]["prompt"]) in seen for r in rows)   # v meraní sa nikdy neobjavia
