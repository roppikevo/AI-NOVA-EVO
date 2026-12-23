"""Patch 249: chosen classes, own seed base, zero overlap with the loop memory before a night."""
import hashlib
from evo.engine import noc as N

def test_parse_classes():
    assert N.parse_classes("d1:1:300,d0:1:300") == [("d1", 1, 300), ("d0", 1, 300)]
    assert N.parse_classes("") == []

def test_overlap():
    a = N.fresh_set("d1", 1, 3, 20_000_000, set())
    seen = {hashlib.sha256(a[1]["prompt"].encode()).hexdigest()[:12]}
    assert N.overlap(a, seen) == 1 and N.overlap(a, set()) == 0
