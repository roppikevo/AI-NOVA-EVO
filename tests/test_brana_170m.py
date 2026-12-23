"""Patch 251: the 170M trunk is not trained until it passes every test."""
import pytest
from evo.engine import brana_170m as B

def test_blocks_trunk(tmp_path, monkeypatch):
    from evo.engine import historia as H
    monkeypatch.setattr(H, "DIR", tmp_path / "historia"); H.seed_closed()
    f = tmp_path / "b.json"
    with pytest.raises(SystemExit):
        B.guard("evo/director/kept/NOVA8-170M-koniec-1415000.pt", f)

def test_other_checkpoints_pass(tmp_path):
    B.guard("evo/releases/NOVA8-88M-v3-v61/nova_model_fp32.pt", tmp_path / "b.json")

def test_all_tests_needed(tmp_path, monkeypatch):
    from evo.engine import historia as H
    monkeypatch.setattr(H, "DIR", tmp_path / "historia"); H.seed_closed()
    f = tmp_path / "b.json"
    for t in B.TESTS[:-1]:
        B.record(t, True, {}, f)
    assert not B.allowed(f)
    B.record(B.TESTS[-1], True, {}, f)
    assert B.allowed(f)
    with pytest.raises(SystemExit):   # patch 257: all old tests passed no longer open the trunk
        B.guard("x-170M", f)

def test_failed_test_blocks(tmp_path):
    f = tmp_path / "b.json"
    for t in B.TESTS:
        B.record(t, True, {}, f)
    B.record("T1_sudca", False, {}, f)
    assert not B.allowed(f)

def test_hooks_present():
    import inspect
    from evo.learning import package_train
    from evo.engine import long_train, train_line, blok_run
    for m in (package_train, long_train, train_line):
        assert "brana_170m.guard" in inspect.getsource(m.main)
    assert "evo.learning.package_train" in inspect.getsource(blok_run)   # the block trains through package_train
