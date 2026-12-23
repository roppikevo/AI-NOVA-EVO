"""Patch 240 (the Creator 5.12 12:46): the first block, sealed and not started."""
from pathlib import Path

from evo.engine import blok_run as B
from evo.engine import classes as K


def test_the_policy_is_the_one_the_creator_wrote():
    p = B.POLICY
    assert p["trunk"]["frozen"] and p["block"]["position"] == "top" and 1 not in p["material"]["forms"]
    assert "hodnosť 4 ani 16" in p["block"]["what"] and B.FP == K.fingerprint(p) and len(B.FP) == 16
    assert set(p["outcomes"]) == {"brana_presla", "blok_spravil_pracu", "zlyhal"} and "v61" in p["champion"]


IT = {"struct": {"facts": [["P", True], ["G", True], ["H", False], ["A", True]],
                 "rules": [[["G", True], ["A", False]], [["P", False], ["F", True]]]}}


def test_the_opening_line_is_the_task_under_the_same_number():
    assert B.opening_line(dict(IT, prompt="Observations: (1) Lamp P is on. (2) Lamp G is on. (3) Lamp H is off. (4) Lamp A is on. Which?")) == "(2) Lamp G is on"
    assert B.opening_ok(IT, "(2) lamp G is on; lamp A is off; (4) lamp A is on")
    assert not B.opening_ok(IT, "(4) lamp G is on; ...")            # wrong number
    assert not B.opening_ok(IT, "(2) lamp G is off; ...")           # flipped
    assert not B.opening_ok(IT, "no numbered line")


def test_the_material_is_only_the_opening_line_never_the_gate_form():
    rows, count = B.material_rows(40, avoid=set())
    assert len(rows) == 40 and 1 not in count["forms"]
    for r in rows:
        s = r["prompt"] + "\n" + r["text"]
        assert B.OBS.fullmatch(s[r["loss_from"]:])
    c = B.checks(rows, set())
    assert c["loss_only_on_the_line"] and c["never_a_z014_or_lamp_task"]


def test_the_verdict_follows_the_sealed_outcomes():
    t = {"opening_forma1": "0" * 300 + "1" * 300, "d1/forma1": "1" * 229 + "0" * 71,
         "d1/forma0": "1" * 259 + "0" * 41, "d0/forma0": "1" * 300, "d0/forma1": "1" * 297 + "0" * 3}
    v61 = "1" * 232 + "0" * 68
    up_open = dict(t, opening_forma1="1" * 600)
    assert B.verdict(t, up_open, v61)["outcome"] == "blok_spravil_pracu"
    assert B.verdict(t, dict(up_open, **{"d1/forma1": "1" * 280 + "0" * 20}), v61)["outcome"] == "brana_presla"
    assert B.verdict(t, t, v61)["outcome"] == "zlyhal"
    fall = dict(up_open, **{"d0/forma0": "1" * 290 + "0" * 10})
    assert B.verdict(t, fall, v61)["outcome"] == "zlyhal" and B.verdict(t, fall, v61)["fell"] == ["d0/forma0"]


def test_it_is_never_started_without_the_creators_sentence():
    assert B.main(["start"]) == 2
    src = Path("evo/engine/director.py").read_text(encoding="utf-8")
    assert "blok_run" not in src


def test_the_twins_differ_only_in_the_number_or_only_in_the_polarity():
    p = "Observations: (1) Lamp P is on. (2) Lamp G is on. (3) Lamp H is off. Which?"
    tw = {k: (a, b) for k, a, b in B.twins(p, "(2) Lamp G is on")}
    assert tw["cislo"] == ("Observations: (1) Lamp P is on. (2) Lamp H is off. (3) Lamp G is on. Which?", "(3) Lamp G is on")
    assert tw["polarita"] == ("Observations: (1) Lamp P is on. (2) Lamp G is off. (3) Lamp H is off. Which?", "(2) Lamp G is off")


def test_the_material_pairs_and_its_checks():
    rows, count = B.material_rows(40, avoid=set())
    c = B.checks(rows[:40], set())
    assert c["the_line_is_a_verbatim_span_of_its_prompt"] and c["pairs_differ_only_in_number_or_polarity"]
    assert c["no_rule_or_conclusion_in_material"] and count["cislo"] > 0 and count["polarita"] > 0


def test_the_opening_errors_are_split_and_step0_must_repeat_the_trunk():
    assert B.opening_kind(IT, "(4) lamp G is on") == "zlé číslo"
    assert B.opening_kind(IT, "(2) lamp G is off") == "otočená polarita"
    assert B.opening_kind(IT, "(2) lamp Z is on") == "iné" and B.opening_kind(IT, "x") == "iné"
    z = {"d1/forma1": "10", "d0/forma0": "11", "d0/forma1": "01"}
    assert B.step0_ok(z, z)["ok"] and not B.step0_ok(dict(z, **{"d1/forma1": "11"}), z)["ok"]


def test_240_3_keeps_240_2_and_seals_the_step_the_rate_and_the_stops():
    assert B.FP_2 == "0f4f3f1c8e9c85ea" and B.FP_3 == K.fingerprint(B.POLICY_3) and B.FP_3 != B.FP_2
    p = B.POLICY_3
    assert p["recipe"]["lr"] == "5e-5" and p["recipe"]["steps_max"] == 1000 and p["recipe"]["probe_at"] == [0, 200, 500, 1000]
    assert p["step0"]["must_repeat_item_by_item"] == {"d1/forma1": 229, "d0/forma0": 300, "d0/forma1": 297, "d1/forma0": 259}
    assert "3 body" in p["anchor"] and "druhý recept nie je" in p["no_second_recipe"] and "len z prvého riadku" in p["loss"]


def _world(tmp_path, monkeypatch, after_lamps):
    import json
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "blok"; (d / "material").mkdir(parents=True)
    rows, _ = B.material_rows(6000, avoid=set())
    (d / "material" / "material.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "start.pt").write_text("x")
    (d / "prepare.json").write_text(json.dumps({"policy": B.FP_2, "checks": {"all_ok": True, "start_checkpoint": str(d / "start.pt"), "new_block": 12}}))
    it = {"prompt": "Observations: (1) Lamp P is on. (2) Lamp G is on.", "options": ["a", "b"], "answer": 0,
          "struct": {"facts": [["P", True], ["G", True]], "rules": []}}
    sets = {k: [dict(it, key=k)] * 10 for k in B.KEYS}
    (tmp_path / "sets.json").write_text(json.dumps({"fingerprint": "f", "sets": sets}))
    base = {"d1/forma1": "1111100000", "d1/forma0": "1111110000", "d0/forma0": "1111111111", "d0/forma1": "1111111110"}
    (tmp_path / "gate.json").write_text(json.dumps({"170M": {k: {"lamps": v} for k, v in base.items()},
                                                   "v61": {"d1/forma1": {"lamps": "1111110000"}}}))
    monkeypatch.setattr(B, "DIR", d); monkeypatch.setattr(B, "SETS", str(tmp_path / "sets.json"))
    monkeypatch.setattr(B, "GATE_V61", str(tmp_path / "gate.json")); monkeypatch.setattr(B, "avoid_prompts", lambda: set())
    trained = []

    import json as _j
    conf = tmp_path / "conf.json"
    conf.write_text(_j.dumps({"fingerprint": "b781179a7a374d0f", "items": [dict(it, key="conf")] * 10}))
    monkeypatch.setattr(B, "CONF", str(conf))
    base["conf"] = "1100000000"

    def measure(ck, items):
        k = items[0]["key"]
        lamps = base[k] if ck.endswith("start.pt") else after_lamps.get(k, base[k])
        th = "(1) lamp P is on" if not ck.endswith("start.pt") else "(2) lamp P is on"
        return lamps, [th] * len(items)

    def train(start, out, stop, resume, block):
        trained.append((stop, resume, block))
        Path(out if stop == 1000 else f"{out}.s{stop}.pt").write_text("x")
        return 0
    return measure, train, trained, base


def test_start_refuses_without_a_sentence_and_stops_when_step0_does_not_repeat(tmp_path, monkeypatch):
    measure, train, trained, base = _world(tmp_path, monkeypatch, {})
    assert B.start("", measure, train) == "bez vety Tvorcu"

    def wrong(ck, items):
        l, t = measure(ck, items)
        return ("0" + l[1:] if items[0]["key"] == "d1/forma0" else l), t
    assert B.start("áno", wrong, train) == "krok0" and trained == []


def test_start_trains_with_pauses_and_the_first_anchor_fall_stops(tmp_path, monkeypatch):
    measure, train, trained, base = _world(tmp_path, monkeypatch, {"d0/forma0": "1111111100"})
    assert B.start("áno", measure, train) == "zlyhal"
    assert trained == [(200, False, 12)]                        # the anchor fell at 200: nothing more learns


def test_start_runs_to_1000_and_reports_the_opening_split(tmp_path, monkeypatch):
    import json
    measure, train, trained, base = _world(tmp_path, monkeypatch, {})
    out = B.start("áno", measure, train)
    assert [t[0] for t in trained] == [200, 500, 1000] and [t[1] for t in trained] == [False, True, True]
    log = [json.loads(l) for l in (B.DIR / "beh.jsonl").read_text().splitlines()]
    s0 = next(r for r in log if r["event"] == "step0")
    assert s0["kinds_forma1"] == {"zlé číslo": 20} and s0["repeat"]["ok"]
    assert out in ("blok_spravil_pracu", "brana_presla", "zlyhal") and log[-1]["event"] == "end"


def test_240_4_decides_on_the_unknown_form_of_depth_1_only_and_keeps_240_3():
    assert B.FP_3 == K.fingerprint(B.POLICY_3) and B.FP_4 == K.fingerprint(B.POLICY_4) and B.FP_4 != B.FP_3
    p = B.POLICY_4
    assert "300 úloh z014 d1/forma1" in p["decision"] and "d0 sa len hlási" in p["decision"]
    assert p["confirmation"]["fingerprint"] == "b781179a7a374d0f" and "nelosuje" in p["confirmation"]["else"]
    assert p["recipe"] == B.POLICY_3["recipe"] and p["step0"] == B.POLICY_3["step0"]


def test_240_4_runs_the_confirmation_set_only_after_a_pass_and_fails_without_it(tmp_path, monkeypatch):
    import json
    measure, train, trained, base = _world(tmp_path, monkeypatch, {})
    seen = []

    def m2(ck, items):
        seen.append(items[0]["key"])
        if items[0]["key"] == "conf":
            return "1100000000", ["(2) lamp P is on"] * len(items)     # the set does not move
        return measure(ck, items)
    out = B.start("áno", m2, train)
    log = [json.loads(l) for l in (B.DIR / "beh.jsonl").read_text().splitlines()]
    if any(r["event"] == "confirmation" for r in log):
        assert seen.index("conf") > len(B.KEYS) * 3 and out == "zlyhal"      # only after the last z014 probe
    s0 = next(r for r in log if r["event"] == "step0")
    assert s0["policy"] == B.FP_4 and "opening_base_d1" in s0 and "opening_base_d0_reported" in s0
