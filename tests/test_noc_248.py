"""Patch 248: the night set leaves out items the loop has already solved."""
import hashlib, inspect
from evo.engine import noc as N

def test_seen_filter():
    a = N.fresh_set("d1", 1, 3, 11_000_000, set())
    seen = {hashlib.sha256(a[0]["prompt"].encode()).hexdigest()[:12]}
    b = N.fresh_set("d1", 1, 3, 11_000_000, set(), seen)
    assert a[0]["prompt"] not in [x["prompt"] for x in b]

def test_default_unchanged():
    assert [x["prompt"] for x in N.fresh_set("d1", 1, 3, 11_000_000, set())] == [x["prompt"] for x in N.fresh_set("d1", 1, 3, 11_000_000, set(), None)]

def test_run_uses_seen():
    assert "seen_hashes()" in inspect.getsource(N.run)
