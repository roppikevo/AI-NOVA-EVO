"""Patch 272 (Tvorca 13.12 19:31 „pokial sa jadro prepracuje mozeme otvorit hlbku 2“, voľba „Obe d1 triedy ≥ 90 %“):
hĺbka 2 sa otvorí, keď základ má na dvoch nezávislých nových sadách po 600 v d1/forma1 aj d1/forma0 aspoň 90 %;
pri tréningu hĺbky 2 sa hĺbka 1 stráži."""
import time

import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O
from evo.engine import plan as P

VOLNE = (lambda: (object(), ""))
CERT_OK = (lambda: [])
VAL_OK = (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})
PRAVIDLO = {"n": 600, "sady_na_triedu": 2, "min_uspesnost": 0.90, "straz_d1": {"n": 300, "max_strata": 9}}


@pytest.fixture
def svet(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    monkeypatch.setattr(H, "CERTIFIKAT_KONTROLA", False)
    monkeypatch.setattr(P, "OUTBOX", tmp_path / "outbox")
    for k in ("DIR", "STOP", "RECIPES", "CHALLENGERS", "KMEN_RETAZE"):
        monkeypatch.setattr(O, k, getattr(O, k))
    monkeypatch.setattr(O, "DIR", tmp_path / "obnova")
    monkeypatch.setattr(O, "STOP", tmp_path / "STOP_OBNOVA")
    H.seed_closed()
    H.reopen(H.OTAZKA_170M, "test")
    return tmp_path


def _svet(svet, podiel_zakladu=1.0, strata_d1=0):
    ops, vol = C.nahradny_svet(svet, zisk=40)

    def sady(n, cls, seed):
        t = time.time_ns()
        return ([{"prompt": f"h-{cls[0]}{cls[1]}-{seed}-{t}-{i}"} for i in range(n)],
                [{"prompt": f"k-{seed}-{t}-{i}"} for i in range(n)], [{"prompt": f"v-{seed}-{t}-{i}"} for i in range(20)])

    def lamp(path, items, dev):
        n, kopia, pr = len(items), "obnova" in str(path), items[0]["prompt"]
        if pr.startswith("h-d1") and not kopia:
            return "".join("1" if i < int(podiel_zakladu * n) else "0" for i in range(n))
        if pr.startswith("h-d1") and kopia:                              # stráž: kópia stratí strata_d1 úloh
            k = int(podiel_zakladu * n)
            return "".join("1" if strata_d1 <= i < k else "0" for i in range(n))
        if pr.startswith("h-d2"):
            k = 100 + (40 if kopia else 0)
            return "".join("1" if i < k else "0" for i in range(n))
        return "1" * n
    ops["sady"], ops["lampy"] = sady, lamp
    return ops, vol


def test_bez_predpisu_ziadna_skuska(svet):
    ops, vol = _svet(svet)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] != "skuska_hlbky2" and not O.hlbka2_otvorena()


def test_splnena_otvori_hlbku2(svet):
    H.predpis(O.HLBKA2, PRAVIDLO, "test")
    ops, vol = _svet(svet, 0.95)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] == "skuska_hlbky2" and r["vysledok"] == "splnena"
    assert all(v == [570, 600] for v in r["cisla"].values()) and len(r["cisla"]) == 4
    assert O.hlbka2_otvorena() and O.aktivne_triedy() == O.TRIEDY + O.TRIEDY_D2
    assert O.stav()["diag_zaklad"] is None                               # ďalšie kolo spraví novú diagnostiku


def test_nesplnena_ostava_zavreta_a_neopakuje_sa(svet):
    H.predpis(O.HLBKA2, PRAVIDLO, "test")
    ops, vol = _svet(svet, 0.89)
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["vysledok"] == "nesplnena"
    assert not O.hlbka2_otvorena() and O.aktivne_triedy() == O.TRIEDY
    r2 = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")                     # na tom istom základe už kolo, nie skúška
    assert r2["stav"] != "skuska_hlbky2"
    assert sum(1 for k in O.kola() if k.get("udalost") == "skuska_hlbky2") == 1


def test_jedna_sada_pod_90_nesplni(svet):
    H.predpis(O.HLBKA2, PRAVIDLO, "test")
    ops, vol = _svet(svet, 0.95)
    lamp = ops["lampy"]
    pocet = {"n": 0}

    def lamp2(path, items, dev):
        if items[0]["prompt"].startswith("h-d10"):
            pocet["n"] += 1
            if pocet["n"] == 2:                                          # druhá sada d1/forma0 len 539/600
                return "1" * 539 + "0" * 61
        return lamp(path, items, dev)
    ops["lampy"] = lamp2
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["vysledok"] == "nesplnena"


def _otvor_d2(svet):
    H.predpis(O.HLBKA2, PRAVIDLO, "test")
    H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca", "preco": "test", "kedy": H._now()})
    O.DIR.mkdir(parents=True, exist_ok=True)
    O.zapis_kolo({"udalost": "skuska_hlbky2", "zaklad": O.KMEN, "vysledok": "splnena"})
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 3, "prijate": [], "stav": "bezi", "diag_zaklad": O.KMEN,
            "legacy": {"zaklad": O.KMEN, "trieda": ["d1", 1]},
            "diag": {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
                     "d2/forma1": {"spravne": 90, "n": 150}, "d2/forma0": {"spravne": 95, "n": 150}}})


def test_d2_kolo_straz_d1_zastavi(svet):
    _otvor_d2(svet)
    ops, vol = _svet(svet, 0.95, strata_d1=12)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["otazka"] == O.otazka("kmen", "H1-opakovanie", ("d2", 1)) and r["stav"] == "zlyhanie"
    kon = [k for k in O.kola() if k.get("udalost") == "koniec"][-1]
    assert kon["cisla"]["straz_d1"][3] == 12 and kon["text"].startswith("stráž hĺbky 1")


def test_d2_kolo_straz_v_limite_prejde(svet):
    _otvor_d2(svet)
    ops, vol = _svet(svet, 0.95, strata_d1=9)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] == "uspech" and r["cisla"]["straz_d1"][3] == 9


def test_stara_otazka_d1_sa_nezmeni_po_otvoreni(svet):
    _otvor_d2(svet)
    st = O.stav()
    assert O.otazka_triedy(st, "H1-opakovanie", ("d1", 1)) == "obnova:kmen:H1-opakovanie"
    assert O.otazka_triedy(st, "H1-opakovanie", ("d2", 1)) == "obnova:kmen:H1-opakovanie:d2f1"


def test_sonda_s33():
    r = C.sonda_hlbky2()["S33_obnova_hlbka2"]
    assert r["presla"], r
    assert "S33_obnova_hlbka2" in C.SONDY
