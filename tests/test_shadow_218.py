"""Patch 218 (the Creator 23.11): the shadow of the slow-forgetting rule - median + replicate, deciding nothing."""
import json

from evo.engine import abilities as A
from evo.engine import shadow_drift as S

M = "skills/deduction/think"


def bits(right, n=100):
    return "1" * right + "0" * (n - right)


def row(name, date, right, role="champion", metric=M):
    return {"name": name, "date": date, "role": role, "board": {metric: {"accuracy": right / 100, "correct": bits(right)}}}


ROWS = [row("v57", "2026-11-13 03:26", 96), row("v58", "2026-11-14 14:51", 98), row("v58", "2026-11-14 18:55", 90),
        row("v59", "2026-11-19 17:46", 99), row("v60", "2026-11-20 02:33", 97), row("v61", "2026-11-20 13:40", 95),
        row("v40", "2026-11-01 10:00", 100)]


def test_one_board_per_version_its_first_since_the_start():
    b = S.version_boards(ROWS, M, "2026-11-05 09:30")
    assert set(b) == {"v57", "v58", "v59", "v60", "v61"} and b["v58"]["accuracy"] == 0.98     # not the later 0.90


def test_the_median_of_an_odd_and_an_even_count():
    b = S.version_boards(ROWS, M, "2026-11-05 09:30")
    assert S.median_of(b) == (["v60"], 0.97)
    del b["v61"]
    assert S.median_of(b) == (["v60", "v58"], 0.975)                 # the mean of the two middle ones


def test_the_select_stage_writes_max_median_flag_and_champion():
    after = {M: {"accuracy": 0.80, "correct": bits(80)}, A.WRITING: {"accuracy": 0.0, "correct": "0"}}
    st = S.select_stage(ROWS, "v61", {M: {"accuracy": 0.95, "correct": bits(95)}}, after, [M])
    r = st[M]
    assert A.WRITING not in st
    assert r["max"] == {"board": "v59", "accuracy": 0.99, "p": r["max"]["p"], "in_worse": True}
    assert r["median"]["boards"] == ["v60"] and r["significant_median"] and r["flag"] and r["worse_than_champion"]


def test_noise_below_the_maximum_is_not_a_median_flag():
    after = {M: {"accuracy": 0.94, "correct": bits(94)}}
    r = S.select_stage(ROWS, "v61", {M: {"accuracy": 0.95, "correct": bits(95)}}, after, [])[M]
    assert not r["flag"] and not r["worse_than_champion"] and r["max"]["in_worse"] is False


def test_with_an_even_count_both_middle_boards_must_show_the_loss():
    rows = [row("a", "2026-11-10 00:00", 90), row("b", "2026-11-11 00:00", 97), row("c", "2026-11-12 00:00", 99),
            row("d", "2026-11-13 00:00", 80)]
    after = {M: {"accuracy": 0.85, "correct": bits(85)}}
    r = S.select_stage(rows, "d", {M: {"accuracy": 0.80, "correct": bits(80)}}, after, [])[M]
    assert r["median"]["boards"] == ["a", "b"] and not r["significant_median"]      # against a (0.90) it is not


def test_the_replicate_stage_keeps_only_what_shows_again():
    stage = {M: {"flag": True, "median": {"boards": ["v60"]}}, "x": {"flag": True, "median": {"boards": ["v60"]}},
             "y": {"flag": False, "median": {"boards": ["v60"]}}}
    rep_after = {M: {"correct": bits(80)}, "x": {"correct": bits(96)}}
    rep_med = {"v60": {M: {"correct": bits(97)}, "x": {"correct": bits(97)}}}
    r = S.replicate_stage(stage, rep_after, rep_med)
    assert r["flagged"] == [M, "x"] and r["replicated"] == [M] and r["unreplicated"] == ["x"]


class World:
    def __init__(self):
        self.calls = []

    def shadow_measure(self, checkpoint, metrics):
        self.calls.append((checkpoint, tuple(metrics)))
        return {m: {"correct": bits(80 if "v60" not in checkpoint else 97)} for m in metrics}


def test_a_shadow_run_writes_its_line_and_measures_each_median_board_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(S, "SHADOW", tmp_path / "shadow.jsonl")
    monkeypatch.setattr(S, "STORE", tmp_path / "store.json")
    rows = ROWS + [{"name": "v61", "date": "2026-11-20 13:40", "role": "champion", "board": {M: {"accuracy": 0.95, "correct": bits(95)}}}]
    monkeypatch.setattr(A, "load", lambda path=None: list(rows))
    (tmp_path / "evo/releases/v60").mkdir(parents=True)
    (tmp_path / "evo/releases/v60/nova_model_fp32.pt").write_text("x")
    st = {"champion": {"name": "v61"}, "attempts": 7, "_last_board": {M: {"accuracy": 0.80, "correct": bits(80)}}}
    w = World()
    out = S.run(st, w, {"recipe": "r"}, "chal.pt", {"worse": [M]}, "v61")
    assert out["funnel"] == {"max_worse": [M], "median_flag": [M], "replicated": [M], "worse_than_champion": [M]}
    S.run(st, w, {"recipe": "r"}, "chal.pt", {"worse": [M]}, "v61")
    assert [c for c in w.calls if "v60" in c[0]] == [("evo/releases/v60/nova_model_fp32.pt", (M,))]   # once, then stored
    assert len((tmp_path / "shadow.jsonl").read_text().splitlines()) == 2
    rep = S.report(tmp_path / "shadow.jsonl")
    assert rep == {"attempts": 2, "max_worse": 2, "median_flag": 2, "replicated": 2, "worse_than_champion": 2,
                   "replicated_and_champion": 2}


def test_without_boards_the_shadow_does_nothing(monkeypatch):
    monkeypatch.setattr(A, "load", lambda path=None: [])
    assert S.run({"champion": {"name": "c"}}, World(), {}, "x", {}, "c") is None


def test_history_counts_the_funnel_of_old_challengers(monkeypatch):
    rows = ROWS + [row("ch1", "2026-11-21 10:00", 80, role="challenger"), row("ch2", "2026-11-21 11:00", 94, role="challenger")]
    monkeypatch.setattr(A, "load", lambda path=None: list(rows))
    h = S.history("2026-11-20 13:40", "v61")
    assert h["challengers"] == 2 and h["median_flag"] == 1 and h["worse_than_champion"] == 1


def test_only_the_thinking_metric_is_measured_alone(monkeypatch):
    seen = []
    monkeypatch.setattr(A, "measure_think", lambda *a, metric=None, **k: seen.append(metric) or {"accuracy": 1, "correct": "1"})
    out = A.measure("ck", "tok", only=[M])
    assert seen == [M] and list(out) == [M]
