import json

import pytest

from evo.engine import historia as H


@pytest.fixture(autouse=True)
def tmp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "DIR", tmp_path / "historia")
    yield


def pc(otazka="q1", **kw):
    args = dict(zmena="vyber", zaklad={"vyber": False}, beh={"vyber": True},
                uspech={"typ": "znamienko", "alfa": 0.05}, kontrola={"trieda": "d0/forma1", "max_strata": 3})
    args.update(kw)
    return H.precommit(otazka, **args)


def test_seed_closed_once_and_blocks_repeat():
    assert H.seed_closed() == len(H.UZAVRETE_TVORCOM)
    assert H.seed_closed() == 0
    rec, why = pc("hlbka-3")
    assert rec is None and any("opakovanie" in w for w in why)


def test_attribution_one_named_change():
    assert H.guard_attribution("a", {"a": 1, "b": 1}, {"a": 2, "b": 1}) == []
    assert H.guard_attribution("a", {"a": 1, "b": 1}, {"a": 2, "b": 2})
    assert H.guard_attribution("b", {"a": 1}, {"a": 2})
    assert H.guard_attribution("a", {"a": 1}, {"a": 1})
    rec, why = pc(zaklad={"vyber": False, "n": 1}, beh={"vyber": True, "n": 2})
    assert rec is None and any("atribúcia" in w for w in why)


def test_rule_must_be_sign_test():
    rec, why = pc(uspech={"typ": "pocit", "alfa": 0.5})
    assert rec is None and why


def test_close_success_then_no_second_run():
    rec, why = pc()
    assert why == [] and rec["odtlacok"]
    v = {"hlavna": {"up": 30, "down": 2, "p": 1e-6}, "kontrola": {"pred": 300, "po": 299}, "nastroj_platny": True}
    out = H.close_run(rec["id"], "r1", "s1", v)
    assert out["verdikt"] == "uspech"
    with pytest.raises(ValueError):
        H.close_run(rec["id"], "r2", "s2", v)


def test_failure_closes_question_and_blocks_reopen():
    rec, _ = pc("q2")
    v = {"hlavna": {"up": 5, "down": 4, "p": 0.5}, "kontrola": {"pred": 300, "po": 300}, "nastroj_platny": True}
    assert H.close_run(rec["id"], "r1", "s1", v)["verdikt"] == "zlyhanie"
    rec2, why = pc("q2")
    assert rec2 is None and any("zavretá" in w for w in why)


def test_control_loss_fails():
    rec, _ = pc("q3")
    v = {"hlavna": {"up": 30, "down": 0, "p": 1e-9}, "kontrola": {"pred": 300, "po": 296}, "nastroj_platny": True}
    assert H.close_run(rec["id"], "r", "s", v)["verdikt"] == "zlyhanie"


def test_invalid_tool_counts_do_not_count_and_close():
    rec, _ = pc("q4")
    v = {"hlavna": {"up": 30, "down": 0, "p": 1e-9}, "kontrola": {"pred": 300, "po": 300}, "nastroj_platny": False}
    assert H.close_run(rec["id"], "r", "s", v)["verdikt"] == "neplatne"
    assert "q4" in H.closed()


def test_tampered_precommit_rejected():
    rec, _ = pc("q5")
    f = H.DIR / H.PRE
    lines = f.read_text(encoding="utf-8").splitlines()
    r = json.loads(lines[-1]); r["kontrola"]["max_strata"] = 50
    lines[-1] = json.dumps(r)
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    v = {"hlavna": {"up": 30, "down": 0, "p": 1e-9}, "kontrola": {"pred": 300, "po": 260}, "nastroj_platny": True}
    with pytest.raises(ValueError):
        H.close_run(rec["id"], "r", "s", v)


def test_open_precommit_blocks_second():
    pc("q6")
    rec, why = pc("q6")
    assert rec is None and why


def test_sets_never_reused():
    items = [{"prompt": f"p{i}"} for i in range(5)]
    assert H.guard_set(items) == []
    H.register_set("r", items)
    assert H.guard_set(items[:2] + [{"prompt": "new"}])
    assert H.guard_set([{"prompt": "a"}, {"prompt": "a"}])
    assert H.guard_set([{"prompt": "z"}], extra_seen={H.item_hash("z")})


def test_tvorca_can_reopen():
    H.seed_closed()
    H._append(H.ROZ, {"otazka": "hlbka-3", "stav": "otvorena", "kto": "tvorca", "preco": "x", "kedy": "t"})
    assert "hlbka-3" not in H.closed()
    H._append(H.ROZ, {"otazka": "hlbka-3", "stav": "otvorena", "kto": "dohlad", "preco": "x", "kedy": "t"})
    H._append(H.ROZ, {"otazka": "d2-useknutie", "stav": "otvorena", "kto": "dohlad", "preco": "x", "kedy": "t"})
    assert "d2-useknutie" in H.closed()
