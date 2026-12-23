"""Patch 257: the 170M training starts only when history lets it (the Creator 9.12 21:26, points 1-8)."""
import pytest

from evo.engine import brana_170m as B
from evo.engine import historia as H

TRUNK = "evo/director/kept/NOVA8-170M-koniec-1415000.pt"
OK_VAL = {"n": 20, "kanarik": 20, "paka": 0}


@pytest.fixture(autouse=True)
def tmp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    monkeypatch.setattr(H, "CERTIFIKAT_KONTROLA", False)   # certifikát balíka testuje test_balik_258
    H.seed_closed()
    yield


def items(tag, n=5):
    return [{"prompt": f"{tag}-{i}"} for i in range(n)]


def pc(**kw):
    odtl = H.predpis("170m", {"uspech": {"typ": "znamienko", "alfa": 0.05, "min_zmien": 20},
                              "kontrola": {"trieda": "d0/forma1", "max_strata": 0}}, "test")["odtlacok"]
    args = dict(zmena="recept", zaklad={"recept": "v61-think-chain"}, beh={"recept": "170M-think-chain"},
                predpis_odtlacok=odtl,
                dovod_novy="kmeň drží hĺbku 0 300/300; recept sa skúša na kmeni prvýkrát",
                ocakava="d1/forma1 jadro samo +20 zmien, viac získaných ako stratených, p < 0,05",
                vyvrati="menej ako 20 zmien, alebo strát viac ako ziskov, alebo d0 stratí viac ako 9")
    args.update(kw)
    return H.precommit_balik(H.OTAZKA_170M, **args)


def test_closed_blocks_trunk_only():
    assert any("bod 1" in w for w in H.pust_170m())
    with pytest.raises(SystemExit):
        B.guard(TRUNK)
    B.guard("evo/releases/NOVA8-88M-v3-v61/nova_model_fp32.pt")


def test_precommit_refused_while_closed():
    rec, why = pc()
    assert rec is None and any("opakovanie" in w for w in why)


def test_reopen_needs_the_creators_sentence():
    with pytest.raises(ValueError):
        H.reopen(H.OTAZKA_170M, "  ")
    H.reopen(H.OTAZKA_170M, "otváram tréning 170M")
    assert any("bod 4" in w for w in H.pust_170m())


def test_old_gate_is_no_reason():
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, why = pc(dovod_novy="T1_sudca a T2_kotvy už prešli")
    assert rec is None and any("bod 2" in w for w in why)
    rec, why = pc(dovod_novy="")
    assert rec is None and any("bod 2" in w for w in why)


def test_one_change_of_three_kinds():
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, why = pc(zaklad={"recept": "a", "material": "x"}, beh={"recept": "b", "material": "y"})
    assert rec is None and any("atribúcia" in w for w in why)
    rec, why = pc(zmena="lr", zaklad={"lr": 1}, beh={"lr": 2})
    assert rec is None and any("bod 3" in w for w in why)


def test_expectation_and_refutation_written_before():
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, why = pc(vyvrati="")
    assert rec is None and any("bod 4" in w or "chýba pre-commit" in w for w in why)


def test_history_must_let_it_through():
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, why = pc()
    assert why == []
    assert any("body 6-8" in w for w in H.pust_170m())
    with pytest.raises(SystemExit):
        B.guard(TRUNK)
    ok, why = H.povol_170m(rec["id"], items("a"), OK_VAL)
    assert why == [] and ok
    assert H.pust_170m() == []
    B.guard(TRUNK)


def test_bad_tool_closes_and_never_repeats():
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, _ = pc()
    ok, why = H.povol_170m(rec["id"], items("b"), {"n": 20, "kanarik": 19, "paka": 0})
    assert ok is None and any("bod 7" in w for w in why)
    assert H.OTAZKA_170M in H.closed()
    assert H.pust_170m()


def test_reused_item_refused():
    H.register_set("staré", items("c"))
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, _ = pc()
    ok, why = H.povol_170m(rec["id"], items("c"), OK_VAL)
    assert ok is None and any("sada" in w for w in why)


def test_refuted_hypothesis_needs_a_new_reason():
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, _ = pc()
    H.povol_170m(rec["id"], items("d"), OK_VAL)
    H.close_run(rec["id"], "r1", "s", {"hlavna": {"up": 5, "down": 5, "p": 0.6},
                                         "kontrola": {"pred": 300, "po": 300}, "nastroj_platny": True})
    assert H.pust_170m()
    H.reopen(H.OTAZKA_170M, "otváram znova")
    rec2, why = pc()
    assert rec2 is None and any("bod 5" in w for w in why)
    rec3, why = pc(dovod_novy="iný, nový dôvod z nového merania")
    assert why == [] and rec3


def test_tampered_precommit_blocks():
    import json
    H.reopen(H.OTAZKA_170M, "otváram")
    rec, _ = pc()
    H.povol_170m(rec["id"], items("e"), OK_VAL)
    f = H.DIR / H.PRE
    lines = f.read_text(encoding="utf-8").splitlines()
    r = json.loads(lines[-1]); r["vyvrati"] = "nič"
    lines[-1] = json.dumps(r)
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert any("zmenený" in w for w in H.pust_170m())
