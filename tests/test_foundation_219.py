"""Patch 219 (the Creator 23.11): binding, negation and transfer - reported beside the judge, never judged."""
import json

from evo.engine import abilities as A
from evo.engine import foundation as F
from evo.learning import thinking


def items():
    return thinking.conflict_items(40, 3, (0, 1, 2, 3))


def board(right_new=0.79, right_form=0.335, conflict="1" * 40):
    return {"skills/recall/new": {"accuracy": right_new}, "skills/recall/form": {"accuracy": right_form},
            "skills/logic-if/new": {"accuracy": 0.8}, "skills/logic-if/form": {"accuracy": 0.4},
            A.THINK: {"accuracy": 1.0, "correct": conflict}}


def test_binding_and_form_over_new_come_from_the_board():
    f = A.foundation(board(), items())
    assert f["binding"] == {"recall_new": 0.79, "recall_form": 0.335, "gap": 0.455}
    assert f["form_over_new"] == {"logic-if": 0.5, "recall": 0.424}


def test_negation_splits_the_chains_by_their_state_changes_and_start():
    its = items()
    f = A.foundation(board(), its)["negation"]
    chains = [it for it in its if thinking.conflict_path(it) and thinking.conflict_path(it)[2]]
    assert sum(v["n"] for v in f["by_changes"].values()) == len(chains)
    assert sum(v["n"] for v in f["chain_start"].values()) == len(chains)
    assert all(v["accuracy"] == 1.0 for v in f["by_changes"].values())
    wrong_on_changes = "".join("0" if (p := thinking.conflict_path(it)) and p[2] and any(bool(r[0][1]) != bool(r[1][1]) for r in p[2])
                               else "1" for it in its)
    g = A.foundation(board(conflict=wrong_on_changes), its)["negation"]["by_changes"]
    assert g["0"]["accuracy"] == 1.0 and all(g[k]["accuracy"] == 0.0 for k in g if k != "0")


def test_the_deltas_are_the_challenger_minus_the_champion():
    ch = {"binding": {"recall_form": 0.3, "gap": 0.5}, "negation": {"by_changes": {"0": {"accuracy": 0.5}},
          "chain_start": {"off": {"accuracy": 0.36}}}, "transfer": {"transfer/logic-if": {"gain": 0.02}}}
    cl = {"binding": {"recall_form": 0.4, "gap": 0.4}, "negation": {"by_changes": {"0": {"accuracy": 0.6}},
          "chain_start": {"off": {"accuracy": 0.46}}}, "transfer": {"transfer/logic-if": {"gain": 0.07}}}
    assert F.deltas(ch, cl) == {"recall_form": 0.1, "binding_gap": -0.1, "negation_changes_0": 0.1,
                                "negation_off_start": 0.1, "transfer/logic-if_gain": 0.05}


class World:
    def __init__(self):
        self.calls = []

    def transfer(self, checkpoint):
        self.calls.append(checkpoint)
        return {"transfer/logic-if": {"direct": 0.8, "think": 0.85 if "chal" in checkpoint else 0.8, "gain": 0.05 if "chal" in checkpoint else 0.0,
                                      "p": 0.1, "correct_direct": "1", "correct_think": "1"}}


def test_a_run_writes_both_sides_and_measures_the_champion_once(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "LOG", tmp_path / "foundation.jsonl")
    monkeypatch.setattr(F, "CHAMPS", tmp_path / "champs.json")
    monkeypatch.setattr(A, "board_of", lambda name, rows=None, role="champion": board())
    monkeypatch.setattr(A, "think_items", lambda n, sample="select": items()[:n])
    st, w = {"attempts": 3, "_last_board": board(right_form=0.4)}, World()
    out = F.run(st, w, {"recipe": "r"}, "chal.pt", {"name": "v61", "checkpoint": "v61.pt"})
    assert out["delta"]["recall_form"] == 0.065 and out["delta"]["transfer/logic-if_gain"] == 0.05
    assert "correct_think" not in out["challenger_side"]["transfer"]["transfer/logic-if"]
    F.run(st, w, {"recipe": "r"}, "chal.pt", {"name": "v61", "checkpoint": "v61.pt"})
    assert w.calls.count("v61.pt") == 1 and w.calls.count("chal.pt") == 2
    assert [r["recipe"] for r in F.report(tmp_path / "foundation.jsonl")] == ["r", "r"]


def test_without_boards_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "LOG", tmp_path / "foundation.jsonl")
    monkeypatch.setattr(A, "board_of", lambda *a, **k: None)
    assert F.run({}, World(), {}, "x", {"name": "c"}) is None and not (tmp_path / "foundation.jsonl").exists()
