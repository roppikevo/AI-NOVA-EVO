"""Patch 229 (the Creator 28.11 13:25-13:27, 18:09): the commitment of the pair under one sealed policy."""
import json
from pathlib import Path

import pytest

from evo.engine import classes as K
from evo.engine import commit_run as C
from evo.learning import retrieval_train


def test_the_policy_is_the_one_the_creator_agreed():
    p = C.POLICY
    assert p["recipe"]["last_blocks"] == 1 and p["recipe"]["rank"] == 16 and p["recipe"]["lr"] == "5e-5"
    assert p["recipe"]["probe_at"] == [200, 500, 1000] and p["recipe"]["steps"] == 1000
    assert set(p["anchors"]) == {"d0", "deduction"} and all(v == 0.03 for v in p["anchors"].values())
    assert "d1" in p["reported"] and p["material"]["class"] == "d0" and len(p["checks"]) == 5
    assert p["success"]["at_least"] == 100 and C.FP == K.fingerprint(p) and len(C.FP) == 16
    assert p["version"] == "229-3" and p["recipe"]["id"] == "zavazok-r16-k" and p["cap"] == 80
    assert p["cut_max"] == {"d0": 0.05, "deduction": 0.05}


def test_the_material_is_new_depth_0_both_directions_and_never_a_probe_or_gate_item():
    avoid = C.avoid_prompts()
    items = C.material_items(40, 1, avoid)
    assert len(items) == 40
    assert all(K.member("d0", K.feats(it)) and C.solver_pair(it) for it in items)
    starts = [K.feats(it)["start"] for it in items]
    assert starts.count("on") == starts.count("off") == 20
    assert not {it["prompt"] for it in items} & avoid
    assert not {it["prompt"] for it in items} & {it["prompt"] for it in K.pool("d0")}       # never the 19 either
    assert {it["prompt"] for it in C.material_items(40, 2, avoid)}.isdisjoint({it["prompt"] for it in items})


THOUGHT = "(1) lampa X svieti; (2) lampa X nesvieti - to si protirečí."


def test_a_row_is_the_own_thinking_and_the_loss_is_only_on_the_commitment(tmp_path):
    items = C.material_items(10, 3, set())
    rows, count = C.rows_of(items, [THOUGHT] * 10)
    assert count["rows"] == 10 and count["shortened"] == 0
    for r, it in zip(rows, items):
        s = r["prompt"] + "\n" + r["text"]
        assert s[r["loss_from"]:] == " " + C.commitment(it, C.solver_pair(it)) + "</think>"
        inner = r["text"][len("<think>"):-len("</think>")]
        assert K.explicit_pair(inner) == C.solver_pair(it) and K.pair_right(it, K.explicit_pair(inner))
    (tmp_path / "material.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    got = retrieval_train.rows_of(tmp_path)
    assert [g[2] for g in got] == [r["loss_from"] for r in rows]


def test_a_long_row_loses_only_the_beginning_of_its_thinking_and_is_never_left_out():
    items = C.material_items(6, 4, set())
    words = lambda s, lang: len(s.split())                          # a fake tokenizer: one token a word
    q = max(words(it["prompt"] + "\n<think> " + C.commitment(it, C.solver_pair(it)), "") for it in items)
    rows, count = C.rows_of(items, [THOUGHT] * 6, ntok=words, max_tokens=q + 4)
    assert count["rows"] == 6 and count["shortened"] >= 1
    for r, it in zip(rows, items):
        kept = r["text"][len("<think>"):r["loss_from"] - len(r["prompt"]) - 1]
        assert THOUGHT.endswith(kept) and r["prompt"] == it["prompt"]
        assert r["text"].endswith(" " + C.commitment(it, C.solver_pair(it)) + "</think>")
        assert words(r["prompt"] + "\n" + r["text"], "") <= q + 4
    with pytest.raises(C.TooLong):
        C.rows_of(items, [THOUGHT] * 6, ntok=words, max_tokens=3)


def test_the_older_material_keeps_its_loss_as_before(tmp_path):
    (tmp_path / "material.jsonl").write_text(json.dumps({"text": "abc", "lang": "sk"}) + "\n")
    assert retrieval_train.rows_of(tmp_path) == [("abc", "sk", None, None)]


def test_the_extractor_takes_the_suffix_and_never_counts_a_wrong_one():
    items = K.pool("d0")[:60]
    thoughts = []
    for it in items:                                                # another pair named earlier in the thinking
        r = C.solver_pair(it)
        other = next((a, b) for a in range(1, 5) for b in range(a + 1, 5) if (a, b) != r)
        thoughts.append(f"({other[0]}) x; ({other[1]}) y - to si protirečí.")
    assert C.extractor_check(items, thoughts)["ok"]


def e(acc, n=200, v=None, cut=0.0):
    r = {"accuracy": acc, "n": n, "correct": "1" * int(acc * n) + "0" * (n - int(acc * n)), "cut": cut}
    if v is not None:
        r["correct_last"] = "1" * v + "0" * (n - v)
    return r


def test_the_verdict_anchors_first_then_the_paired_rise_of_the_indices():
    base = {"d0": e(0.675, v=80), "deduction": e(0.93), "d1": e(0.555, 155)}
    up = {**base, "d0": e(0.66, v=110)}
    assert C.verdict(base, up)["outcome"] == "success"                       # the probe may stay or drop <= 3 points
    assert C.verdict(base, {**up, "d1": e(0.40, 155)})["outcome"] == "success"   # depth 1 only reported
    assert C.verdict(base, {**up, "d0": e(0.64, v=110)})["fell"] == ["d0"]
    assert C.verdict(base, {**up, "deduction": e(0.89)})["outcome"] == "anchor_fell"
    assert C.verdict(base, {**base, "d0": e(0.675, v=95)})["outcome"] == "no_rise"   # paired but under 100
    b100 = {**base, "d0": e(0.675, v=100)}
    assert C.verdict(b100, {**b100, "d0": e(0.675, v=100)})["outcome"] == "no_rise"  # 100 without a paired rise
    assert C.verdict(base, base)["outcome"] == "no_rise"
    assert C.verdict(base, {**up, "d0": e(0.66, v=110, cut=0.06)})["fell"] == ["cut:d0"]       # cut thinking falls
    assert C.verdict(base, {**up, "deduction": e(0.93, cut=0.08)})["outcome"] == "anchor_fell"
    assert C.verdict(base, {**up, "d0": e(0.66, v=110, cut=0.05)})["outcome"] == "success"


def test_the_last_named_pair_counts():
    assert C.last_pair("(1) a; (3) b - to si protirečí. rozpor: 1 a 3. rozpor: 2 a 4.") == (2, 4)
    assert C.last_pair("(2) a; (4) b - they contradict.") == (2, 4)                 # no sentence: the 228 column
    assert C.last_pair("nothing") is None


def test_nothing_is_released_or_judged_and_the_run_needs_the_checks():
    src = Path(C.__file__).read_text(encoding="utf-8")
    assert "import judge" not in src and "from evo.engine import director" not in src and "release(" not in src
    assert "unlink" not in src and "rmtree" not in src
    assert 'c.get("policy") != FP or not c.get("all_ok")' in src


def test_the_trainer_puts_the_loss_only_after_the_cut():
    pytest.importorskip("torch")
    from evo.learning import package_train

    class Tok:
        def lang_id(self, lang):
            return 3

        def encode(self, s):
            return [ord(c) for c in s]

    row = ("ab cd rozpor: 1 a 2.", "sk", 5, None)
    x, tgt = package_train.targets(*package_train.encode_rows(Tok(), [row]))
    live = [int(v) for v in tgt[0] if int(v) != -100]
    assert "".join(chr(v) for v in live) == " rozpor: 1 a 2."
    x2, tgt2 = package_train.targets(*package_train.encode_rows(Tok(), [("ab", "sk", None, None)]))
    assert [int(v) for v in tgt2[0]] == [ord("a"), ord("b")]
