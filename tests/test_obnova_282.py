"""Patch 282 (Tvorca 18.12.2026 22:20 „suhlasim“): 1) hypotézy Qwen4 pre logiku hneď dopredu, 2) matematika a
programovanie cez rebrík náročnosti (stupne 1-4, skúška stupňa, H7 = krátke reťaze zo skladača). Testy nikdy nepíšu do
skutočného evo/director/obnova (patch 271)."""
import json
import tempfile
from pathlib import Path

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import oblasti as OB
from evo.engine import obnova as O

OK = ((lambda: (object(), "")), (lambda: []), (lambda vit: {"n": 20, "kanarik": 20, "paka": 0}))


@pytest.fixture
def svet():
    from evo.engine import plan as PL
    stare = (O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX)
    with C.docasna_historia(), tempfile.TemporaryDirectory() as d:
        PL.OUTBOX = Path(d) / "outbox"
        H.reopen(H.OTAZKA_170M, "test")
        ops, vol = C.nahradny_svet(Path(d), zisk=0)
        O.BANKA = O.RECIPES / "qwen4-banka"
        try:
            yield Path(d), ops, vol
        finally:
            O.DIR, O.STOP, O.RECIPES, O.CHALLENGERS, O.KMEN_RETAZE, O.BANKA, PL.OUTBOX = stare


def _otvor(rebrik=True):
    H._append(H.ROZ, {"otazka": O.OTAZKA_OBLASTI, "stav": "otvorena", "kto": "tvorca", "preco": "test", "kedy": H._now()})
    if rebrik:
        H.predpis(O.REBRIK, {"n": 10, "min_uspesnost": 0.9, "sady_na_triedu": 2}, "test")


# ------------------------------------------------------------------------------------------------ úlohy a skladač

@pytest.mark.parametrize("ob", OB.OBLASTI)
@pytest.mark.parametrize("sp", [1, 2, 3])
def test_ulohy_stupna_su_overene_a_retaz_konci_spravnou_odpovedou(ob, sp):
    its = [OB.item_stupna(ob, sp, 50_000 + i, i % 3) for i in range(400)]
    assert all(OB.over(i) for i in its)
    assert not any(OB.over({**i, "answer": (i["answer"] + 1) % 4}) for i in its)
    assert all(i["feat"]["stupen"] == sp and i["feat"]["typ"] in OB.TYPY_STUPNA[ob][sp] for i in its)
    for i in its:
        r = OB.retaz(i)
        assert r is not None and r.split()[-1] == i["options"][i["answer"]]
    assert len({i["prompt"] for i in its}) > 300


def test_meno_triedy_a_rozklad():
    assert OB.meno_triedy("mat", 1) == "mat1" and OB.meno_triedy("prog", 4) == "prog"
    assert OB.rozlož("prog3") == ("prog", 3) and OB.rozlož("mat") == ("mat", 4)
    assert OB.je_oblast(("mat2", 0)) and OB.je_oblast(("prog", 1)) and not OB.je_oblast(("d2", 0))
    assert OB.item("mat", 5) == OB.item_stupna("mat", 4, 5)        # stupeň 4 = úlohy patchu 281 bez zmeny


def test_skladac_pocita_s_prednostou_a_kroky_su_spravne():
    assert OB.retaz_mat("What is 3 + 4 * 5?") == "4 * 5 = 20; 3 + 20 = 23"
    assert OB.retaz_mat("Compute 7 * 6.") == "7 * 6 = 42"
    assert OB.retaz_mat("12 - 30 = ?") == "12 - 30 = -18"
    assert OB.retaz_mat("Continue the sequence: 9, 6, 3, 0, ?") == "9 - 6 = 3; 0 - 3 = -3"
    assert OB.retaz_mat("What is the remainder when 100 is divided by 7?") == "7 * 14 = 98; 100 - 98 = 2"
    assert OB.retaz_prog("x = 5\ny = x * 3\nprint(y - 4)" + OB.PROG_OTAZKA) == "x = 5; y = 5 * 3 = 15; 15 - 4 = 11; print 11"
    assert OB.retaz_prog("v = [1, 2]\nprint(sum(v))" + OB.PROG_OTAZKA) is None      # nepodporované -> žiadna reťaz
    from evo.engine import qwen4_banka as Q
    for ob in OB.OBLASTI:
        for sp in (1, 2, 3):
            for i in range(100):
                assert Q.aritmetika_sedi(OB.retaz(OB.item_stupna(ob, sp, i)))


def test_zla_retaz_sa_neprijme():
    it = OB.item_stupna("mat", 1, 3)
    zle = {**it, "answer": (it["answer"] + 1) % 4}
    assert OB.retaz(zle) is None


# ------------------------------------------------------------------------------------------------ cyklus

def test_bez_predpisu_rebrika_ostava_stupen_4(svet):
    _otvor(rebrik=False)
    assert set(OB.TRIEDY) <= set(O.aktivne_triedy())
    assert "H7-skladac" not in [h["id"] for h in O.katalog()]


def test_s_predpisom_su_v_cykle_triedy_stupna_1_a_h7_prva(svet):
    _otvor()
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi"})
    obl = [c for c in O.aktivne_triedy() if OB.je_oblast(c)]
    assert obl == [("mat1", 1), ("mat1", 0), ("prog1", 1), ("prog1", 0)]
    st = O.stav()
    assert [h["id"] for h in O.poradie_katalogu(st, ("mat1", 1))][:1] == ["H7-skladac"]
    for cls in (("d1", 1), ("d2", 0)):
        assert "H7-skladac" not in [h["id"] for h in O.poradie_katalogu(st, cls)]


def test_skuska_stupna_posunie_stupen_a_nesplnena_sa_neopakuje(svet):
    d, ops, vol = svet
    _otvor()
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi", "diag_zaklad": O.KMEN, "diag": {}})
    ops["sady"] = lambda n, cls, seed: ([OB.item(cls[0], seed + i, cls[1]) for i in range(n)], [], [])
    ops["lampy"] = lambda p, items, dev: ("1" if items[0]["kind"] == "mat" and items[0]["feat"]["stupen"] == 1 else "0") * len(items)
    r = [O.kolo(ops, *OK, "cpu") for _ in range(3)]
    assert [(x["oblast"], x["stupen"], x["vysledok"]) for x in r] == [("mat", 1, "splnena"), ("mat", 2, "nesplnena"), ("prog", 1, "nesplnena")]
    st = O.stav()
    assert st["stupne"] == {"mat": 2} and st["diag_zaklad"] is None and O.potrebne_stupne(st) == []
    ev = [k for k in O.kola() if k.get("udalost") == "skuska_stupna"]
    assert len(ev) == 3 and all(len(e["cisla"]) == 4 for e in ev)        # 2 sady x 2 formy
    assert "skuska_stupna" in O.DOKONCENE


def test_skuska_na_hranici_prahu(svet):
    d, ops, vol = svet
    _otvor()
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi"})
    ops["sady"] = lambda n, cls, seed: ([OB.item(cls[0], seed + i, cls[1]) for i in range(n)], [], [])
    ops["lampy"] = lambda p, items, dev: "1" * 9 + "0" * (len(items) - 9) if items[0]["kind"] == "mat" else "1" * 8 + "00"
    r1, r2 = O.kolo(ops, *OK, "cpu"), O.kolo(ops, *OK, "cpu")
    assert r1["vysledok"] == "splnena" and r1["oblast"] == "mat"          # 9/10 = 90 % stačí
    assert (r2["oblast"], r2["stupen"]) == ("mat", 2) and r2["vysledok"] == "splnena"
    r3 = O.kolo(ops, *OK, "cpu")
    assert (r3["oblast"], r3["vysledok"]) in (("mat", "splnena"), ("prog", "nesplnena"))


def test_kolo_h7_prida_material_skladaca(svet):
    d, ops, vol = svet
    _otvor()
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi"})
    for ob in OB.OBLASTI:
        O.zapis_kolo({"udalost": "skuska_stupna", "zaklad": O.KMEN, "oblast": ob, "stupen": 1, "vysledok": "nesplnena"})
    ops["diagnostika"] = lambda z, dev: {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                                         "mat1/forma1": {"spravne": 60, "n": 150}, "mat1/forma0": {"spravne": 70, "n": 150},
                                         "prog1/forma1": {"spravne": 65, "n": 150}, "prog1/forma0": {"spravne": 80, "n": 150}}
    mats = {}
    t = ops["trening"]
    ops["trening"] = lambda zk, out, m, h, t=t: (mats.setdefault(h["id"], list(m)), t(zk, out, m, h))[1]
    r = O.kolo(ops, *OK, "cpu")
    assert r["otazka"] == "obnova:kmen:H7-skladac" and r["stav"] == "zlyhanie"
    assert "skladac:mat1/forma1" in vol and any("skladac-mat1f1" in m for m in mats["H7-skladac"])
    assert [k["n"] for k in O.kola() if k.get("udalost") == "material_skladaca"] == [1]
    pc = [p for p in H._read(H.PRE) if "H7-skladac" in json.dumps(p)]
    assert any("stupeň 1" in json.dumps(p, ensure_ascii=False) for p in pc)


def test_triedy_s_hypotezou_ucitela_idu_prve(svet):
    _otvor()
    H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca", "preco": "test", "kedy": H._now()})
    m = O.BANKA / "Q4-L01"
    m.mkdir(parents=True, exist_ok=True)
    (m / "material.jsonl").write_text('{"prompt": "p", "text": "t"}\n', encoding="utf-8")
    hy = [{"id": "Q4-L01", "zmena": "material", "qwen4": True, "oblast": "logika", "steps": 6000, "lr": 5e-5, "rank": 16,
           "material": str(m), "popis": "test"}]
    (O.BANKA / "hypotezy.json").write_text(json.dumps(hy), encoding="utf-8")
    H.predpis(O.KATALOG_Q4, {"odtlacok": H.fp(hy), "n": 1}, "test")
    H.predpis(O.PORADIE_Q4, {"pred": ["H5-chyby", "H6-vzor"]}, "test")
    st = {"zaklad": O.KMEN, "zaklad_id": "kmen", "diag_zaklad": O.KMEN,
          "diag": {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                   "d2/forma1": {"spravne": 125, "n": 150}, "d2/forma0": {"spravne": 120, "n": 150},
                   "mat1/forma1": {"spravne": 30, "n": 150}, "mat1/forma0": {"spravne": 31, "n": 150},
                   "prog1/forma1": {"spravne": 30, "n": 150}, "prog1/forma0": {"spravne": 32, "n": 150}}}
    assert O.dalsia_uloha(st)[1] == ("mat1", 1)                 # bez predpisu: najslabšia trieda
    H.predpis(O.UCITEL_PRVY, {"logika_qwen4": "hneď"}, "test")
    h, cls = O.dalsia_uloha(st)
    assert cls == ("d2", 0) and h["id"] == "H5-chyby"
    for hid in ("H5-chyby", "H6-vzor"):
        H._append(H.ROZ, {"otazka": O.otazka_triedy(st, hid, ("d2", 0)), "stav": "zavreta", "kto": "test", "preco": "t", "kedy": H._now()})
    assert O.dalsia_uloha(st)[0]["id"] == "Q4-L01"
    H._append(H.ROZ, {"otazka": O.otazka_triedy(st, "Q4-L01", ("d2", 0)), "stav": "zavreta", "kto": "test", "preco": "t", "kedy": H._now()})
    assert O.dalsia_uloha(st)[1] == ("d2", 1)                  # druhá trieda s otvorenou hypotézou učiteľa
    H._append(H.ROZ, {"otazka": O.otazka_triedy(st, "Q4-L01", ("d2", 1)), "stav": "zavreta", "kto": "test", "preco": "t", "kedy": H._now()})
    assert O.dalsia_uloha(st)[1] == ("mat1", 1)                # učiteľ vyčerpaný -> zas podľa slabiny


def test_stara_diagnostika_stupna_neplati_po_posune(svet):
    _otvor()
    st = {"zaklad": O.KMEN, "zaklad_id": "kmen", "diag_zaklad": O.KMEN, "stupne": {"mat": 2},
          "diag": {"d1/forma1": {"spravne": 1, "n": 2}, "d1/forma0": {"spravne": 1, "n": 2}, "mat1/forma1": {"spravne": 1, "n": 2},
                   "mat1/forma0": {"spravne": 1, "n": 2}, "prog1/forma1": {"spravne": 1, "n": 2}, "prog1/forma0": {"spravne": 1, "n": 2}}}
    assert not O.diag_aktualna(st)
    st["diag"].update({"mat2/forma1": {"spravne": 1, "n": 2}, "mat2/forma0": {"spravne": 1, "n": 2}})
    assert O.diag_aktualna(st)
