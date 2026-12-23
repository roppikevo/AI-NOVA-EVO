"""Patch 261 - vykonávač plánu Tvorcu naostro (krok B). Skutočné meranie na karte overuje dymová skúška pri nasadení;
tu sa skúša riadenie s náhradným meraním. Predpoveď: claude/nova-predpoved-faza2-2026-12-12.md (projekt)."""
import pytest

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import plan as P

VOLNE = (lambda: (object(), ""))
CERT_OK = (lambda: [])


@pytest.fixture
def svet(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    monkeypatch.setattr(P, "OUTBOX", tmp_path / "outbox")
    monkeypatch.setattr(P, "STOP_PLAN", tmp_path / "STOP_PLAN")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    return tmp_path, inbox


def _ev(meno):
    return [e["stav"] for e in H._read(P.PLANY) if e.get("plan") == meno and e.get("kto") == "vykonavac"]


def test_pravidlo_cisla():
    r, why = P.pravidlo_cisla("Prejde, len ak d1/forma1 má aspoň 20 zmien, p < 0,05 a d0/forma1 nestratí viac ako 9 z 300.")
    assert why == [] and r == {"min_zmien": 20, "alfa": 0.05, "max_strata": 9, "z": 300}
    assert P.pravidlo_cisla("Prejde, len ak p < 0,05.")[0] is None
    assert P.pravidlo_cisla("aspoň 20 zmien, p < 0,10, nestratí viac ako 9 z 300")[1] == ["alfa musí byť najviac 0,05"]


def test_konfig_merania_len_z_textu():
    p, _ = P.rozloz(C.SONDA_RUN)
    konf, why = P.konfig_merania(P.krok(p, 1))
    assert why == [] and konf["postup"] == "overovac" and konf["n"] == 300
    assert konf["hlavna"] == ("d1", 1) and konf["kontrola"] == ("d0", 1)
    k = dict(P.krok(p, 1), text=P.krok(p, 1)["text"].replace("Jadro samo proti jadru s overovačom", "kmeň proti kópii neexistuje.pt"))
    assert "neexistuje" in P.konfig_merania(k)[1][0]
    k = dict(P.krok(p, 1), text=P.krok(p, 1)["text"].replace("d0/forma1 a", "d2/forma1 a", 1).replace("a d0/forma1 nestratí", "a d2/forma1 nestratí"))
    assert any("kontrola" in w for w in P.konfig_merania(k)[1])


def test_plan_krok_po_kroku_a_stop(svet):
    _, inbox = svet
    calls = []

    def h(meno, k, konf):
        calls.append(k["n"])
        return {"verdikt": "uspech" if k["n"] == 1 else "zlyhanie", "preco": "test"}
    (inbox / "plan-sonda-run.txt").write_text(C.SONDA_RUN, encoding="utf-8")
    for _ in range(5):
        P.run_once({"meranie": h}, inbox, VOLNE, CERT_OK)
    assert calls == [1, 2]
    assert _ev("sonda-run") == ["start", "PRESIEL", "start", "STOP"]
    log = (svet[0] / "outbox" / "job-plan-sonda-run.log").read_text(encoding="utf-8")
    assert "krok 1 PREŠIEL" in log and "krok 2 STOP" in log and "žiadna náhrada" in log


def test_vsetky_kroky_presli_koniec(svet):
    _, inbox = svet
    (inbox / "plan-sonda-run.txt").write_text(C.SONDA_RUN, encoding="utf-8")
    for _ in range(5):
        P.run_once({"meranie": lambda m, k, c: {"verdikt": "uspech", "preco": "test"}}, inbox, VOLNE, CERT_OK)
    assert _ev("sonda-run") == ["start", "PRESIEL"] * 3 + ["KONIEC"]


def test_stop_plan_karta_certifikat(svet):
    tmp, inbox = svet
    (inbox / "plan-sonda-run.txt").write_text(C.SONDA_RUN, encoding="utf-8")
    (tmp / "STOP_PLAN").write_text("stop")
    assert P.run_once({}, inbox, VOLNE, CERT_OK)[0]["stav"] == "STOP_PLAN"
    (tmp / "STOP_PLAN").unlink()
    r = P.run_once({"meranie": lambda *a: pytest.fail("karta je obsadená")}, inbox, lambda: (None, "karta trénuje"), CERT_OK)
    assert r[-1]["stav"] == "caka" and _ev("sonda-run") == []
    P.run_once({"meranie": lambda *a: pytest.fail("certifikát neplatí")}, inbox, VOLNE, lambda: ["kód sa zmenil"])
    assert _ev("sonda-run") == ["STOP"]


def test_stary_plan_bez_suboru_sa_nespusti(svet):
    _, inbox = svet
    H._append(P.PLANY, {"plan": "stary", "krok": 0, "stav": "zapisany", "kto": "tvorca",
                        "text": C.SONDA_RUN.replace("sonda-run", "stary"), "kedy": "2026-12-11 10:00"})
    P.run_once({"meranie": lambda *a: pytest.fail("starý plán sa nespúšťa")}, inbox, VOLNE, CERT_OK)
    assert _ev("stary") == []


def test_odmietnuty_subor_v_tieni(svet):
    _, inbox = svet
    (inbox / "plan-zle.txt").write_text("Plán zle. Krok 1. Vyzývateľ.", encoding="utf-8")
    P.run_once({}, inbox, VOLNE, CERT_OK)
    d = P.tien("plan-zle", H._read(P.PLANY))
    assert d[0]["rozhodnutie"] == "odmietnuty_text"


def test_sondy_vykonavaca_vsetky_presli():
    r = C.sondy_vykonavaca()
    assert set(r) == set(C.SONDY_VYKONAVACA) and all(v["presla"] for v in r.values()), r
    assert set(C.SONDY_VYKONAVACA) <= set(C.SONDY)
