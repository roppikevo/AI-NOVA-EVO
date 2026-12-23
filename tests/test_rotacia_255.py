"""Patch 255/256: rotácia skúšok (Tvorca 9.12) - poradie, prvý čistý záznam rozhoduje, prienik > 0 nerozhoduje,
čistý neúspech zavrie triedu, obsadená karta -> nič na karte, useknutie na procesore popri nej, kontrola d0 9 z 300,
useknutie: > 50 % príčina, < 25 % zavreté, 25-50 % vypadne."""
from pathlib import Path

import pytest

from evo.engine import historia as H
from evo.engine import rotacia as R


@pytest.fixture
def tmp(monkeypatch, tmp_path):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    monkeypatch.setattr(R, "DIR", tmp_path / "rot")
    return tmp_path


def noc_rec(up=25, down=0, p=0.0, d0_down=0, prienik=(0, 0), fmt=1, **kw):
    k1, k0 = f"d1/forma{fmt}", f"d0/forma{fmt}"
    tri = {t: 1 for t in R.TRI}
    rec = {"kmen": "NOVA8-170M-koniec-1415000", "semienka": 20_000_000, "prienik_s_pamatou": list(prienik),
           "triedy": {k1: {"jadro": 230, "s_overovacom": 230 + up - down, "up": up, "down": down, "p": p, "n": 300},
                      k0: {"jadro": 300, "s_overovacom": 300 - d0_down, "up": 0, "down": d0_down, "p": 1.0, "n": 300}},
           "stavy": {k1: dict(tri), k0: dict(tri)},
           "validacia": {k1: {"platny": True}, k0: {"platny": True}}}
    rec.update(kw)
    return rec


def usek_rec(cut=10, other=80, prienik=0, kanarik=20):
    return {"kmen": "NOVA8-170M-koniec-1415000", "semienka": 30_000_000, "prienik_s_pamatou": [prienik],
            "pocty": {R.TRI_USEK[0]: 300 - cut - other, R.TRI_USEK[1]: cut, R.TRI_USEK[2]: other},
            "validacia": {"platny": kanarik >= 18, "kanarik": kanarik, "paka": 0}}


RUNS = {"noc": lambda pol: noc_rec(fmt=pol["classes"][0][1]), "useknutie": lambda pol, k: usek_rec()}


def test_order_and_excluded():
    assert [p["id"] for p in R.ZOZNAM] == ["d1/forma1 + d0/forma1", "d1/forma0 + d0/forma0", "useknutie d2 (procesor)"]
    assert R.ZOZNAM[2]["karta"] is False and R._polozky("karta") == [0, 1] and R._polozky("cpu") == [2]
    flat = str(R.ZOZNAM)
    assert "('d2', 1" not in flat and "d3" not in flat
    src = Path("evo/engine/rotacia.py").read_text(encoding="utf-8")
    assert "package_train(" not in src and ".backward(" not in src and "<= 3" not in src


def test_first_clean_decides_then_not(tmp):
    z = R.krok("karta", RUNS, busy="")
    assert z["zaznam"] == "rozhoduje" and z["verdikt"] == "uspech"
    assert R.stav_otazky("trieda:d1/forma1") == "rozhodnuta"
    assert R.krok("karta", RUNS, busy="")["polozka"].startswith("d1/forma0")
    z = R.krok("karta", RUNS, busy="")
    assert z["polozka"].startswith("d1/forma1") and z["zaznam"] == "nerozhoduje" and "rozhodnuta" in z["dovod"]


def test_overlap_does_not_decide_and_moves_on(tmp):
    runs = {"noc": lambda pol: noc_rec(prienik=(3, 0), fmt=pol["classes"][0][1]), "useknutie": RUNS["useknutie"]}
    z = R.krok("karta", runs, busy="")
    assert z["zaznam"] == "nerozhoduje" and "prienik" in z["dovod"]
    assert R.stav_otazky("trieda:d1/forma1") == "otvorena"
    assert R.krok("karta", runs, busy="")["polozka"].startswith("d1/forma0")


def test_missing_fields_not_clean(tmp):
    r = noc_rec(); del r["kmen"]; r["stavy"]["d0/forma1"].pop(R.TRI[2])
    why = R.necisty(r, R.ZOZNAM[0])
    assert any("kmeňa" in w for w in why) and any("tri počty" in w for w in why)


def test_clean_failure_closes_and_list_goes_on(tmp):
    runs = {"noc": lambda pol: (noc_rec(up=5, down=4, p=0.5, fmt=1) if pol["classes"][0][1] == 1 else noc_rec(fmt=0)),
            "useknutie": RUNS["useknutie"]}
    z = R.krok("karta", runs, busy="")
    assert z["zaznam"] == "rozhoduje" and z["verdikt"] == "zlyhanie"
    assert R.stav_otazky("trieda:d1/forma1") == "zavreta"
    assert all(R.krok("karta", runs, busy="")["polozka"].startswith("d1/forma0") for _ in range(3))


def test_control_loss_fails():
    assert R.verdikt(noc_rec(d0_down=9), R.ZOZNAM[0])[0] == "uspech"
    assert R.verdikt(noc_rec(d0_down=10), R.ZOZNAM[0])[0] == "zlyhanie"
    assert R.verdikt(noc_rec(d0_down=4), R.ZOZNAM[0])[0] == "uspech"     # „3 body“ sa nepoužijú
    assert R.verdikt(noc_rec(up=19, down=0, p=0.000002), R.ZOZNAM[0])[0] == "zlyhanie"


def test_busy_card_takes_next(tmp):
    runs = {"noc": lambda pol: pytest.fail("karta je obsadená"), "useknutie": RUNS["useknutie"]}
    z = R.krok("karta", runs, busy="karta trénuje")
    assert z["spustena"] is False
    z = R.krok("cpu", runs, busy="karta trénuje")
    assert z["polozka"].startswith("useknutie") and z["spustena"]


def test_all_closed_does_not_wait(tmp):
    for p in R.ZOZNAM[:2]:
        H._append(H.ROZ, {"otazka": p["otazka"], "stav": "zavreta", "kto": "dohlad", "preco": "t", "kedy": "t"})
    z = R.krok("karta", RUNS, busy="")
    assert z["spustena"] and z["zaznam"] == "nerozhoduje"
    H._append(H.ROZ, {"otazka": "d2-useknutie", "stav": "vypadla", "kto": "dohlad", "preco": "t", "kedy": "t"})
    assert R.krok("cpu", {"useknutie": lambda pol, k: pytest.fail("vypadla")})["spustena"] is False


def test_crash_is_recorded_and_moves_on(tmp):
    def boom(pol):
        raise RuntimeError("x")
    z = R.krok("karta", {"noc": boom, "useknutie": RUNS["useknutie"]}, busy="")
    assert z["zaznam"] == "nerozhoduje" and "RuntimeError" in z["dovod"]
    assert R.krok("karta", RUNS, busy="")["polozka"].startswith("d1/forma0")


def test_creator_reopen_resets():
    roz = [{"otazka": "d2-useknutie", "stav": "zavreta", "kto": "tvorca"},
           {"otazka": "d2-useknutie", "stav": "otvorena", "kto": "tvorca"}]
    assert R.stav_otazky("d2-useknutie", roz) == "otvorena"
    roz.append({"otazka": "d2-useknutie", "stav": "otvorena", "kto": "dohlad"})
    assert R.stav_otazky("d2-useknutie", roz) == "otvorena"
    roz.append({"otazka": "d2-useknutie", "stav": "vypadla", "kto": "dohlad"})
    assert R.stav_otazky("d2-useknutie", roz) == "vypadla"


def test_useknutie_verdict(tmp):
    assert R.verdikt(usek_rec(cut=60, other=40), R.ZOZNAM[2])[0] == "uspech"
    assert R.verdikt(usek_rec(cut=60, other=40, kanarik=17), R.ZOZNAM[2])[0] != "uspech"
    assert R.verdikt(usek_rec(cut=24, other=76), R.ZOZNAM[2])[0] == "zlyhanie"
    assert R.verdikt(usek_rec(cut=24, other=70), R.ZOZNAM[2])[0] == "bez_vety"     # 25,5 % nezavrie
    z = R.krok("cpu", {"useknutie": lambda pol, k: usek_rec(cut=30, other=70)})
    assert z["zaznam"] == "rozhoduje" and z["verdikt"] is None and "vypadla" in z["dovod"]
    assert R.stav_otazky("d2-useknutie") == "vypadla"
    assert R.krok("cpu", {"useknutie": lambda pol, k: pytest.fail("netočí sa")})["spustena"] is False


def test_noc_records_four_things():
    s = Path("evo/engine/noc.py").read_text(encoding="utf-8")
    assert 'rec["kmen"] = Path(S.TRUNK).stem' in s and "counts3(S.summary(res))" in s
    from evo.engine import noc as N
    c = N.counts3({"overovač prijal myslenie jadra": 5})
    assert all(c[t] == (5 if t.startswith("overovač") else 0) for t in N.TRI)
