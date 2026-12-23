"""Patch 284: riaditeľ pri štarte maže len svoje prerušené pokusy, nie základy a kópie cyklu obnovy (19.12 11:33)."""
from evo.engine import director as D
from evo.engine import obnova as O


def test_recover_necha_subory_obnovy(tmp_path, monkeypatch):
    ch = tmp_path / "challengers"
    ch.mkdir()
    for n in ("attempt-1323.pt", "polish-x-1.pt", "NOVA8-170M-obnova-cb5d914b-H5-chyby-81fe2b0aab0bb7f9.pt",
              "NOVA8-170M-obnova-2de2abc8-Q4-L01-8e89e2a89ee2d2a4.pt"):
        (ch / n).write_text("x")
    monkeypatch.setattr(D, "DIR", tmp_path)
    D.recover({"current": None})
    assert sorted(p.name for p in ch.iterdir()) == ["NOVA8-170M-obnova-2de2abc8-Q4-L01-8e89e2a89ee2d2a4.pt",
                                                    "NOVA8-170M-obnova-cb5d914b-H5-chyby-81fe2b0aab0bb7f9.pt"]


def test_cyklus_obnovy_pomenuva_kopie_s_chranenou_predponou():
    assert O.CHALLENGERS.name == "challengers" and D.OBNOVA_PREFIX == "NOVA8-170M-obnova-"
    import inspect
    assert 'f"NOVA8-170M-obnova-{zi}-{h[\'id\']}-{pc[\'id\']}.pt"' in inspect.getsource(O.kolo)
