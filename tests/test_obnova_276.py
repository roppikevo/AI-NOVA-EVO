"""Patch 276 (Tvorca 14.12 14:06 „Ano“): po otvorení hĺbky 2 sa zbierajú aj vlastné reťaze hĺbky 2 a idú do materiálu
všetkých hypotéz (raz na základ)."""
import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import obnova as O
from evo.engine import plan as P

VOLNE = (lambda: (object(), ""))
CERT_OK = (lambda: [])
VAL_OK = (lambda vit: {"n": 20, "kanarik": 20, "paka": 0})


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


def _svet(svet):
    ops, vol = C.nahradny_svet(svet, zisk=0)
    plany, mats = [], {}
    z = ops["zber_retazi"]
    ops["zber_retazi"] = lambda zaklad, out, dev, *a: (plany.append(a[0] if a else None), z(zaklad, out, dev))[1]
    t = ops["trening"]
    ops["trening"] = lambda zaklad, out, m, h: (mats.setdefault(h["id"], list(m)), t(zaklad, out, m, h))[1]
    return ops, vol, plany, mats


def test_bez_hlbky2_ziadny_zber_d2(svet):
    ops, vol, plany, mats = _svet(svet)
    O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert O.PLAN_D2 not in plany and not any("retaze-d2" in m for m in mats["H1-opakovanie"])


DIAG_D2 = {"d1/forma1": {"spravne": 140, "n": 150}, "d1/forma0": {"spravne": 141, "n": 150},
           "d2/forma1": {"spravne": 90, "n": 150}, "d2/forma0": {"spravne": 95, "n": 150}}


def _otvor(trieda_slabiny):
    H._append(H.ROZ, {"otazka": O.OTAZKA_HLBKA2, "stav": "otvorena", "kto": "tvorca", "preco": "test", "kedy": H._now()})
    O.DIR.mkdir(parents=True, exist_ok=True)
    O.zapis_kolo({"udalost": "skuska_hlbky2", "zaklad": O.KMEN, "vysledok": "splnena"})
    diag = dict(DIAG_D2)
    if trieda_slabiny == "d1":
        diag = {k: ({"spravne": 50, "n": 150} if k == "d1/forma1" else v) for k, v in diag.items()}
    O.uloz({"zaklad": O.KMEN, "zaklad_id": "kmen", "kolo": 0, "prijate": [], "stav": "bezi", "diag": diag,
            "diag_zaklad": O.KMEN, "legacy": {"zaklad": O.KMEN, "trieda": ["d2", 1] if trieda_slabiny == "d2" else ["d1", 1]}})


def test_s_hlbkou2_zber_d2_raz_na_zaklad(svet):
    _otvor("d2")
    ops, vol, plany, mats = _svet(svet)
    O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert plany.count(O.PLAN_D2) == 1
    assert all(any("retaze-d2" in m for m in mm) for mm in mats.values()) and len(mats) == 2
    assert [k for k in O.kola() if k.get("udalost") == "material_retazi_d2"]


def test_plan_d2():
    assert O.PLAN_D2 == [("d2", 1), ("d2", 0)]


def test_sonda_s37():
    r = C.sonda_retazi_d2()["S37_obnova_retaze_d2"]
    assert r["presla"], r
    assert "S37_obnova_retaze_d2" in C.SONDY


def test_patch279_trieda_hlbky1_bez_retazi_d2(svet):
    _otvor("d1")                                            # slabina d1/forma1 -> tréning hĺbky 1
    ops, vol, plany, mats = _svet(svet)
    O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert plany.count(O.PLAN_D2) == 0 and mats and not any("retaze-d2" in m for mm in mats.values() for m in mm)
