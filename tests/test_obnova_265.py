"""Patch 265 (Tvorca 12.12 22:28 „Cieľ je kvalita a učenie … jadro musí mať poriadny základ“, 22:29 „Áno“):
kópia sa stane základom až po potvrdení na druhej úplne novej sade."""
import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import meranie as M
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
    monkeypatch.setattr(O, "DIR", tmp_path / "obnova")             # patch 271: nikdy nie skutočný kola.jsonl
    monkeypatch.setattr(O, "STOP", tmp_path / "STOP_OBNOVA")
    H.seed_closed()
    H.reopen(H.OTAZKA_170M, "test")
    return tmp_path


def test_obe_merania_novy_zaklad(svet):
    ops, _ = C.nahradny_svet(svet, zisk=40)
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    st = O.stav()
    assert r["potvrdenie"] == "potvrdene" and st["zaklad"] != O.KMEN
    assert st["prijate"][-1]["potvrdenie_cisla"]["hlavna"][2:4] == [40, 0]


def test_sonda_potvrdenia():
    r = C.sonda_potvrdenia()["S27_obnova_potvrdenie"]
    assert r["presla"], r
    assert "S27_obnova_potvrdenie" in C.SONDY


def test_kopia_zo_stareho_kola_sa_najprv_potvrdi(svet):
    ops, vol = C.nahradny_svet(svet, zisk=40)
    q = O.otazka("kmen", "H1-opakovanie")
    kopia = str(O.CHALLENGERS / "NOVA8-170M-obnova-kmen-H1-opakovanie-x.pt")
    M.zapis(f"{q}:hlavna", "s", "d1/forma0", 200, 300, up=40, down=0)        # trieda kola z merania (pred patchom 265)
    O.uloz({"zaklad": kopia, "zaklad_id": O.zid(kopia), "kolo": 1, "stav": "bezi",
            "prijate": [{"kopia": kopia, "otazka": q, "kolo": 1, "kedy": "x"}]})
    r = O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")
    assert r["stav"] == "potvrdene" and not any(v.startswith("trening") for v in vol)   # najprv potvrdenie, žiadny tréning
    assert O.stav()["zaklad"] == kopia


def test_neoverena_kopia_zo_stareho_kola_vrati_kmen(svet):
    ops, _ = C.nahradny_svet(svet, zisk=0)
    q = O.otazka("kmen", "H1-opakovanie")
    kopia = str(O.CHALLENGERS / "NOVA8-170M-obnova-kmen-H1-opakovanie-x.pt")
    O.uloz({"zaklad": kopia, "zaklad_id": O.zid(kopia), "kolo": 1, "stav": "bezi",
            "prijate": [{"kopia": kopia, "otazka": q, "kolo": 1, "kedy": "x"}]})
    assert O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] == "neoverene"
    st = O.stav()
    assert st["zaklad"] == O.KMEN and q in H.closed() and O.dalsia_hypoteza(st)["id"] == "H2-lr"


def test_pad_potvrdenia_dvakrat_stop(svet):
    ops, _ = C.nahradny_svet(svet)
    ops["sady"] = lambda *a: (_ for _ in ()).throw(RuntimeError("pád"))
    kopia = str(O.CHALLENGERS / "k.pt")
    O.uloz({"zaklad": kopia, "zaklad_id": "k", "kolo": 1, "stav": "bezi",
            "prijate": [{"kopia": kopia, "otazka": O.otazka("kmen", "H1-opakovanie"), "kolo": 1, "kedy": "x",
                         "predtym": O.KMEN, "trieda": ["d1", 1]}]})
    assert [O.kolo(ops, VOLNE, CERT_OK, VAL_OK, "cpu")["stav"] for _ in range(3)] == ["pad", "pad", "chyba"]
