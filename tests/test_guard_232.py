"""Patch 232: the deploy guard - a patch may not quietly weaken the tests."""
from evo.engine import test_guard as G

OLD = '''
import pytest

def test_a():
    assert 1
    assert 2

def test_b():
    with pytest.raises(ValueError):
        int("x")
'''


def test_the_same_or_stronger_tests_pass():
    assert G.compare({"tests/t.py": OLD}, {"tests/t.py": OLD}) == []
    more = OLD + "\ndef test_c():\n    assert 3\n"
    assert G.compare({"tests/t.py": OLD}, {"tests/t.py": more, "tests/new.py": "def test_x():\n    assert 1\n"}) == []


def test_a_removed_test_fewer_checks_or_a_lost_file_stop_the_deploy():
    assert "tests gone: test_b" in G.compare({"tests/t.py": OLD}, {"tests/t.py": OLD.split("def test_b")[0]})[0]
    assert "checks 3 -> 2" in G.compare({"tests/t.py": OLD}, {"tests/t.py": OLD.replace("    assert 2\n", "")})[0]
    assert "file is gone" in G.compare({"tests/t.py": OLD}, {})[0]
    assert "does not parse" in G.compare({"tests/t.py": OLD}, {"tests/t.py": "def test_a(:\n"})[0]
