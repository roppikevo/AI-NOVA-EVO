"""The optional lookup block of generation 8 (4.11): exact copy at the start, the same numbers in pieces."""

import torch

from nova import surgery
from nova.core8 import build_nova8

CFG = {"arch": "nova8", "vocab_size": 50, "d_model": 32, "pattern": "LLLL", "heads": 2}


def _ckpt():
    torch.manual_seed(0)
    m = build_nova8(CFG)
    return {"config": dict(CFG), "model_state_dict": m.state_dict()}


def test_surgery_adds_the_block_and_the_model_computes_exactly_what_it_did():
    ck = _ckpt()
    new = surgery.apply(ck, {"op": "add_retrieval", "layer": 2, "dim": 16, "wv": 2})
    assert new["config"]["ret_layer"] == 2 and any(k.startswith("ret.") for k in new["model_state_dict"])
    a, b = build_nova8(ck["config"]), build_nova8(new["config"])
    a.load_state_dict(ck["model_state_dict"]); b.load_state_dict(new["model_state_dict"])
    x = torch.randint(1, 50, (2, 40))
    a.train(); b.train()
    assert torch.allclose(a(x)[0], b(x)[0], atol=1e-6)
    assert surgery.apply(new, {"op": "add_retrieval"}) is None          # one block only


def test_reading_in_pieces_gives_the_same_numbers_as_one_pass():
    cfg = {**CFG, "ret_layer": 1, "ret_dim": 16, "ret_wv": 2}
    torch.manual_seed(1)
    m = build_nova8(cfg)
    torch.nn.init.normal_(m.ret.o.weight, std=0.5)                     # a trained block (not silent)
    m.train()
    x = torch.randint(1, 50, (2, 30))
    whole = m(x)[0]
    st, parts = None, []
    for s in range(0, 30, 7):
        lg, st = m(x[:, s:s + 7], st)
        parts.append(lg)
    assert len(st) == len(m.blocks) + 1
    assert torch.allclose(whole, torch.cat(parts, 1), atol=1e-4)


def test_a_layer_added_below_keeps_the_lookup_behind_the_same_block():
    new = surgery.apply(_ckpt(), {"op": "add_retrieval", "layer": 2, "dim": 16})
    grown = surgery.add_layer(new, position=0)
    assert grown["config"]["ret_layer"] == 3


def test_practice_rows_in_other_ways_of_asking_find_the_answer_and_the_asked_box(tmp_path):
    import json
    from evo.learning import retrieval_train, skills

    it = skills.item("recall", 5, fmt=3)
    ans = it["options"][it["answer"]]
    (tmp_path / "material.jsonl").write_text(json.dumps({"lang": it["lang"], "text": it["prompt"] + " " + ans,
                                                         "topic": "recall", "form": 3}, ensure_ascii=False) + "\n")
    (s, lang, cut, box), = retrieval_train.rows_of(tmp_path)
    assert s[cut:].strip() == ans and box is not None and box < cut


def test_a_wider_query_starts_exact_and_reads_the_same_in_pieces():
    new = surgery.apply(_ckpt(), {"op": "add_retrieval", "layer": 1, "dim": 16, "wv": 2})
    torch.manual_seed(3)
    new["model_state_dict"]["ret.o.weight"] = torch.randn_like(new["model_state_dict"]["ret.o.weight"])
    wide = surgery.apply(new, {"op": "widen_query", "qwin": 4})
    assert wide["config"]["ret_qwin"] == 4 and surgery.apply(wide, {"op": "widen_query", "qwin": 4}) is None
    a, b = build_nova8(new["config"]), build_nova8(wide["config"])
    a.load_state_dict(new["model_state_dict"]); b.load_state_dict(wide["model_state_dict"])
    a.train(); b.train()
    x = torch.randint(1, 50, (2, 30))
    assert torch.allclose(a(x)[0], b(x)[0], atol=1e-5)
    with torch.no_grad():
        b.ret.qbias.copy_(torch.tensor([0.0, -1.0, -0.5, -2.0]))
    whole = b(x)[0]
    st, parts = None, []
    for s in range(0, 30, 7):
        lg, st = b(x[:, s:s + 7], st)
        parts.append(lg)
    assert torch.allclose(whole, torch.cat(parts, 1), atol=1e-4)
    assert not torch.allclose(whole, a(x)[0], atol=1e-3)                 # the earlier queries now count


def test_the_window_can_start_open_enough_to_learn():
    new = surgery.apply(_ckpt(), {"op": "add_retrieval", "layer": 1, "dim": 16, "wv": 2})
    wide = surgery.apply(new, {"op": "widen_query", "qwin": 3, "start": -6.0})
    assert wide["model_state_dict"]["ret.qbias"].tolist() == [0.0, -6.0, -6.0]


def test_the_copy_head_starts_nearly_silent_and_reads_the_same_in_pieces():
    import torch.nn.functional as F
    ck = _ckpt()
    new = surgery.apply(ck, {"op": "add_copy", "dim": 8, "start": -6.0})
    assert new["config"]["copy_dim"] == 8 and surgery.apply(new, {"op": "add_copy"}) is None
    a, b = build_nova8(ck["config"]), build_nova8(new["config"])
    a.load_state_dict(ck["model_state_dict"]); b.load_state_dict(new["model_state_dict"])
    a.train(); b.train()
    x = torch.randint(1, 50, (2, 30))
    pa, pb = F.log_softmax(a(x)[0], -1).exp(), b(x)[0].exp()
    assert torch.allclose(pb.sum(-1), torch.ones(2, 30), atol=1e-4)          # a distribution
    assert (pa - pb).abs().max() < 0.01                                      # gate 0.25 %: nearly the old model
    with torch.no_grad():
        b.copy.g.bias.fill_(0.0)
        torch.nn.init.normal_(b.copy.q.weight); torch.nn.init.normal_(b.copy.k.weight)
    whole = b(x)[0]
    st, parts = None, []
    for s in range(0, 30, 7):
        lg, st = b(x[:, s:s + 7], st)
        parts.append(lg)
    assert torch.allclose(whole, torch.cat(parts, 1), atol=1e-4)


def test_copy_and_lookup_together_carry_both_in_pieces():
    new = surgery.apply(_ckpt(), {"op": "add_retrieval", "layer": 1, "dim": 16, "wv": 2})
    new = surgery.apply(new, {"op": "add_copy", "dim": 8, "start": 0.0})
    m = build_nova8(new["config"]); m.load_state_dict(new["model_state_dict"])
    torch.nn.init.normal_(m.ret.o.weight, std=0.5)
    m.train()
    x = torch.randint(1, 50, (2, 25))
    whole = m(x)[0]
    st, parts = None, []
    for s in range(0, 25, 6):
        lg, st = m(x[:, s:s + 6], st)
        parts.append(lg)
    assert len(st) == len(m.blocks) + 2
    assert torch.allclose(whole, torch.cat(parts, 1), atol=1e-4)
    from nova import stepper8
    assert not stepper8.supports(m)
