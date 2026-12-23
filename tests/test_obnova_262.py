"""Patch 262 - cyklus obnovy jadra (Tvorca 12.12 21:09-21:18). Riadenie cyklu s náhradnými operáciami (bez karty).
Predpoveď: claude/nova-predpoved-obnova-2026-12-12.md (projekt)."""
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
    H.seed_closed()
    return tmp_path


def test_zavreta_trening_170m_cyklus_stoji(svet):
    ops, vol = C.nahradny_svet(svet)
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] == "stoji" and vol == []


def test_prijatie_novy_zaklad_a_dalsie_kolo(svet):
    H.reopen(H.OTAZKA_170M, "test")
    ops, vol = C.nahradny_svet(svet, zisk=40)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    st = O.stav()
    assert r["stav"] == "uspech" and st["zaklad"] != O.KMEN and st["prijate"][0]["otazka"] == "obnova:kmen:H1-opakovanie"
    assert r["cisla"]["hlavna"][:4] == [100, 140, 40, 0]
    vol.clear()
    r2 = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r2["otazka"] == O.otazka(st["zaklad_id"], "H1-opakovanie")
    assert vol[0] == "diagnostika" and "zber" in vol and "opakovanie" in vol    # nový základ = nová diagnostika a materiál


def test_bateria_padne_zaklad_ostava_dalsia_hypoteza(svet):
    H.reopen(H.OTAZKA_170M, "test")
    ops, vol = C.nahradny_svet(svet, pokles=5.0)
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] == "zlyhanie"
    assert O.stav()["zaklad"] == O.KMEN and H.OTAZKA_170M not in H.closed()
    assert O.dalsia_hypoteza(O.stav())["id"] == "H2-lr"


def test_pokles_pod_limitom_neprekazi(svet):
    H.reopen(H.OTAZKA_170M, "test")
    ops, _ = C.nahradny_svet(svet, pokles=4.9)
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] == "uspech"


def test_pad_jeden_opakovaci_pokus_potom_stop(svet):
    H.reopen(H.OTAZKA_170M, "test")
    ops, _ = C.nahradny_svet(svet)
    ops["trening"] = lambda *a: (_ for _ in ()).throw(RuntimeError("pád"))
    assert [O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] for _ in range(3)] == ["pad", "pad", "chyba"]
    assert O.stav()["stav"] == "chyba"


def test_karta_obsadena_nic(svet):
    H.reopen(H.OTAZKA_170M, "test")
    ops, vol = C.nahradny_svet(svet)
    assert O.kolo(ops, lambda: (None, "rotácia"), CERT_OK, VAL_OK, "cpu")["stav"] == "caka" and vol == []


def test_stop_subor_a_certifikat(svet):
    H.reopen(H.OTAZKA_170M, "test")
    ops, vol = C.nahradny_svet(svet)
    O.STOP.parent.mkdir(parents=True, exist_ok=True)
    O.STOP.write_text("stop")
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] == "STOP_OBNOVA"
    O.STOP.unlink()
    assert O.kolo(ops, VOLNE, lambda: ["kód sa zmenil"], VAL_OK, "cpu")["stav"] == "stoji" and vol == []


def test_historia_obnova_je_170m():
    assert H.je_170m("obnova:kmen:H1-opakovanie") and H.je_170m(H.OTAZKA_170M) and not H.je_170m("trieda:d1/forma1")


def test_bateria_horsie_a_verdikt():
    z = {"a": {"accuracy": 0.6}, "b": {"accuracy": 0.5}}
    k = {"a": {"accuracy": 0.55}, "b": {"accuracy": 0.46}}
    assert O.bateria_horsie(z, k, 5) == [("a", -5.0)]
    v = O.verdikt_vstup({"hlavna": {"up": 30, "down": 0, "p": 0.001}, "kontrola": {"strata": 0}, "nastroj_platny": True}, [("a", -5.0)], 9)
    assert v["kontrola"]["strata"] == 10 and v["kontrola"]["doplnok"]["zlyhal"]


def test_sondy_obnovy_vsetky_presli():
    r = C.sondy_obnovy()
    assert set(r) == set(C.SONDY_OBNOVY) and all(v["presla"] for v in r.values()), r
    assert "evo/engine/obnova.py" in C.BALIK
