"""Patch 286 (Tvorca 20.12.2026 20:57 „mozno bolo by dobre dat jadru nejake odmenovanie. ked sa mu nieco podari aby mal aj
odmenu skor si bude vedome svojho posunu.“, 21:00 „sprav to odmenovanie a ked bude krivka na hranici nahody tak podla toho
dostane hodnotu.“). Testy nikdy nepíšu do skutočného evo/director/obnova (patch 271)."""
import tempfile
from pathlib import Path

import pytest
import torch

from evo.engine import certifikacia as C
from evo.engine import historia as H
from evo.engine import noc as N
from evo.engine import obnova as O
from evo.learning import odmena as OD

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


def _mat(k=4):
    return {"prompt": "What is 2 + 3?", "options": [str(5 + i) for i in range(k)], "answer": 0, "kind": "mat", "lang": "en"}


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_hodnota_voci_nahode_ocakavana_nula(k):
    it = _mat(k)
    c = 1 / k
    assert OD.hodnota(it, "", 0) == (1.0, "spravne")
    assert OD.hodnota(it, "", 1)[0] == pytest.approx(-c / (1 - c))
    assert OD.ocakavana_pri_nahode(it) == pytest.approx(0.0, abs=1e-12)
    # hádanie: každá možnosť rovnako často -> priemerná odmena 0
    assert sum(OD.hodnota(it, "", j)[0] for j in range(k)) / k == pytest.approx(0.0, abs=1e-12)


def test_logika_lampy_myslenia_tip_a_chyba():
    its = [it for it in N.fresh_set("d1", 0, 10, 986_100_000, set()) if O.retaz(it)][:4]
    assert its
    for it in its:
        zly = (it["answer"] + 1) % len(it["options"])
        assert OD.hodnota(it, O.retaz(it), zly) == (1.0, "lampy_spravne")      # lampy z myslenia rozhodnú, nie výber
        assert OD.hodnota(it, "", it["answer"]) == (0.0, "tip_spravne")        # bez myslenia správne = tip
        h, druh = OD.hodnota(it, "", zly)
        assert druh == "tip_zle" and h < 0


def test_vyhody_skupiny():
    assert OD.vyhody([1.0, 1.0, 1.0]) is None
    assert OD.vyhody([0.0]) is None
    v = OD.vyhody([1.0, -1 / 3, -1 / 3, 1.0])
    assert sum(v) == pytest.approx(0.0, abs=1e-9) and v[0] > 0 > v[1]


class _Tok:
    def lang_id(self, lang):
        return 4

    def encode(self, s):
        return [20 + (ord(ch) % 10) for ch in s][:5]


class _Model(torch.nn.Module):
    """Jadro so stavom: chamtivo píše 7, 8 a potom </think>; vzorkovanie dá aj iné tokeny."""
    carries_state = True

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, states=None):
        n = 0 if states is None else states[0]
        b, t = x.shape
        lg = torch.zeros(b, t, 40)
        pos = n + t
        nxt = 7 if pos <= 7 else 8 if pos == 8 else 11
        lg[:, -1, nxt] = 5.0
        return lg, [pos]


def test_pokusy_prvy_chamtivo_ako_meranie():
    torch.manual_seed(0)
    po = OD.pokusy(_Model(), _Tok(), {"lang": "en", "prompt": "abc"}, 6, 1.0, "cpu")
    assert len(po) == 6
    assert po[0] == ([7, 7, 8], True)                   # prompt 1+4+1 = 6 tokenov -> 7, 7, 8, potom </think>
    assert all(len(t) <= OD.CAP for t, _ in po)


def test_bez_predpisu_h8_nie_je_v_katalogu(svet):
    assert O.H8 not in O.katalog()
    assert all(h["id"] != "H8-odmena" for h in O.poradie_katalogu(O.stav(), ("d1", 1)))


def test_s_predpisom_h8_prva_a_kolo_pripravi_ulohy(svet):
    d, ops, vol = svet
    H.predpis(O.ODMENA, {"odmena": "test"}, "test")
    assert O.poradie_katalogu(O.stav(), ("d2", 0))[0]["id"] == "H8-odmena"
    assert O.poradie_katalogu(O.stav(), ("prog1", 1))[0]["id"] == "H8-odmena"
    seen = []
    t0 = ops["trening"]
    ops["trening"] = lambda z, out, mats, h: seen.append(h) or t0(z, out, mats, h)
    r = O.kolo(ops, *OK, "cpu")
    assert "H8-odmena" in r["otazka"]
    assert any(v.startswith("odmena:") for v in vol)
    h8 = [h for h in seen if h["id"] == "H8-odmena"]
    assert h8 and h8[0]["_ulohy"].endswith("f1") and Path(h8[0]["_ulohy"], "ulohy.jsonl").exists()
    ev = [e for e in O.kola() if e.get("udalost") == "material_odmeny"]
    assert ev and ev[0]["n"] == 1 and "jadro samo" in ev[0]["pomoc"]
    pc = [p for p in H._read(H.PRE) if "H8-odmena" in p["otazka"]]
    assert pc and pc[0]["zmena"] == "postup" and "odmenovanie" in pc[0]["dovod_novy"]


def test_prazdne_ulohy_su_technicka_chyba(svet):
    d, ops, vol = svet
    H.predpis(O.ODMENA, {"odmena": "test"}, "test")

    def prazdne(z, out, cls, dev):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "ulohy.jsonl").write_text("", encoding="utf-8")
        return 0
    ops["zber_odmeny"] = prazdne
    r = O.kolo(ops, *OK, "cpu")
    assert r["stav"] == "pad" and "odmenou" in r["preco"]


def test_trening_vola_odmenu_s_ulohami(svet, monkeypatch):
    zachyt = []
    monkeypatch.setattr(O.subprocess, "run", lambda cmd, **k: zachyt.append(cmd) or O.subprocess.CompletedProcess(cmd, 0, "", ""))
    O.trening("z.pt", "o.pt", ["m1", "m2"], {**O.H8, "_ulohy": "u"})
    O.trening("z.pt", "o.pt", ["m1"], O.KATALOG[1])
    assert zachyt[0][2] == "evo.learning.odmena" and zachyt[0][zachyt[0].index("--ulohy") + 1] == "u"
    assert zachyt[0][zachyt[0].index("--material") + 1] == "m1,m2"
    assert zachyt[1][2] == "evo.learning.package_train" and "--ulohy" not in zachyt[1]


def test_sonda_s46():
    r = C.sonda_odmeny()["S46_obnova_odmena"]
    assert r["presla"], r["detail"]


def test_286b_davka_hodnotenia_ako_lampy():
    """Patch 286b: 20.12 21:34 prvé kolo H8 spadlo na CUDA OOM - výber možnosti po 64 kontextoch naraz (logity cez celý
    slovník). Hodnotenie ide po 8 ako lampy a spätný prechod po 8 sekvenciách."""
    import inspect
    src = inspect.getsource(OD.main)
    assert "score_options(model, tok, ctx, dev, batch=8)" in src and "batch=64" not in src
    assert '"--mikro", type=int, default=8' in src
