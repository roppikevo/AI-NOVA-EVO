"""Patch 221 (the Creator 23.11): how often the thinking cap stopped the core, by depth - reported, never judged."""
from evo.engine import abilities as A
from evo.engine import director as d


def board(cuts):
    feat = [{"depth": dep, "cut": c} for dep, c in cuts]
    return {A.THINK: {"correct": "1" * len(feat), "feat": feat}}


def test_the_cut_is_counted_by_depth_and_missing_on_old_boards():
    b = board([(0, 0), (0, 0), (3, 1), (3, 1), (3, 0)])
    assert A.cut_by_depth(b[A.THINK]) == {0: 0.0, 3: round(2 / 3, 4)}
    old = {A.THINK: {"correct": "11", "feat": [{"depth": 0}, {"depth": 3}]}}
    assert A.cut_by_depth(old[A.THINK]) is None
    r = A.depth_report(old, b)
    assert r["useknutie_po_hlbkach"] is None and r["after"]["useknutie_po_hlbkach"][3] == round(2 / 3, 4)


def test_a_warning_only_above_the_limit():
    assert d.cut_warning({0: 0.0, 3: 0.2}) is None and d.cut_warning(None) is None
    w = d.cut_warning({"0": 0.05, "3": 0.35})
    assert w["hlbky"] == {3: 0.35} and w["hranica"] == d.CUT_WARN


def test_think_once_reports_a_cut(monkeypatch):
    import sys
    import types

    from nova.tokenizer import END_THINK_ID

    class Logits:
        def __init__(self, t):
            self.t = t

        def argmax(self):
            return self.t

    def writer_of(t):
        class Writer:
            def __init__(self, model, ids, device):
                self.logits = Logits(t)

            def push(self, x):
                pass
        return Writer
    tok = types.SimpleNamespace(lang_id=lambda lang: 0, encode=lambda s: [1], decode=lambda out, skip_special=True: "x" * len(out))
    mod = types.ModuleType("nova.stepper")
    monkeypatch.setitem(sys.modules, "nova.stepper", mod)
    other = END_THINK_ID + 1000
    cuts = []
    for t in (other, END_THINK_ID):
        mod.Writer = writer_of(t)
        A.think_once(None, tok, {"lang": "sk", "prompt": "p"}, "cpu", cap=3, cut=cuts)
    assert cuts == [True, False]
