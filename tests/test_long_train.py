"""Long training loop on a tiny CPU model (offline)."""

import json

import numpy as np
import torch
import torch.nn as nn

from evo.engine import long_train as lt


class Tiny(nn.Module):
    def __init__(self, vocab=50):
        super().__init__()
        self.emb = nn.Embedding(vocab, 32)
        self.rnn = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Linear(32, vocab)

    def forward(self, x, states=None):
        h, s = self.rnn(self.emb(x), states)
        return self.head(h), s


def _data(n=64, L=17, vocab=50):
    base = (np.arange(L)[None, :] + np.arange(n)[:, None]) % vocab  # learnable pattern
    return base.astype(np.int32)


def test_lr_schedule():
    assert lt.lr_at(0, 1000, 1e-3, 100) < lt.lr_at(99, 1000, 1e-3, 100)
    assert abs(lt.lr_at(100, 1000, 1e-3, 100) - 1e-3) < 1e-9
    assert abs(lt.lr_at(1000, 1000, 1e-3, 100) - 1e-4) < 1e-9


def test_training_improves_and_saves(tmp_path):
    torch.manual_seed(0)
    r = lt.long_train(Tiny(), _data(), _data(16), steps=120, out_dir=tmp_path, meta={"tag": "t"},
                      batch_size=8, lr=3e-3, warmup=10, eval_every=40, save_every=40,
                      progress=tmp_path / "p.jsonl", stop_file=tmp_path / "STOP", log=lambda *_: None)
    assert r["best_val"] < r["val_start"]
    assert r["stop_reason"] in ("steps_done", "early_stopping")
    assert (tmp_path / "t-best.pt").exists() and (tmp_path / "t-last.pt").exists()
    rows = [json.loads(l) for l in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert rows[-1]["step"] <= 120


def test_stop_file_and_resume(tmp_path):
    (tmp_path / "STOP").write_text("")
    m = Tiny()
    r = lt.long_train(m, _data(), _data(16), steps=100, out_dir=tmp_path, meta={"tag": "t"},
                      batch_size=4, eval_every=50, save_every=50, progress=tmp_path / "p.jsonl",
                      stop_file=tmp_path / "STOP", log=lambda *_: None)
    assert r["stop_reason"] == "stop_file" and r["steps_done"] == 1
    ck = torch.load(tmp_path / "t-last.pt", weights_only=False)
    r2 = lt.long_train(Tiny(), _data(), _data(16), steps=20, out_dir=tmp_path, meta={"tag": "t"},
                       batch_size=4, eval_every=10, save_every=10, resume=ck,
                       progress=tmp_path / "p.jsonl", stop_file=tmp_path / "STOP", log=lambda *_: None)
    assert r2["steps_done"] == 20


def test_load_tokens_caches(tmp_path):
    p = tmp_path / "train.txt"
    p.write_text("1 2 3 4\n5 6 7 8\n")
    a = lt.load_tokens(p)
    assert a.shape == (2, 4) and (tmp_path / "train.npy").exists()
    assert (lt.load_tokens(p) == a).all()


def test_gradient_accumulation(tmp_path):
    """accum batches per optimizer step: one step, `accum` forward passes; the gradient is their mean."""
    torch.manual_seed(0)
    m = Tiny()
    calls = []
    orig = m.forward
    m.forward = lambda *a: (calls.append(1), orig(*a))[1]
    r = lt.long_train(m, _data(), _data(16), steps=6, out_dir=tmp_path, meta={"tag": "a"},
                      batch_size=4, accum=3, lr=3e-3, warmup=1, eval_every=1000, save_every=1000,
                      progress=tmp_path / "p.jsonl", stop_file=tmp_path / "STOP", log=lambda *_: None)
    assert r["steps_done"] == 6
    assert len(calls) >= 18          # 6 steps x 3 micro-batches (+ evaluation passes)


def test_a_resumed_run_reads_new_rows_not_the_first_segment_again(tmp_path, monkeypatch):
    """17.10: every segment of a generation was seeded the same way and replayed the first segment's rows."""
    seen = []
    orig = lt._dataset_rows

    def spy(rng, n_train, n, focus, focus_frac):
        idx = orig(rng, n_train, n, focus, focus_frac)
        seen.append(tuple(idx.tolist()))
        return idx
    monkeypatch.setattr(lt, "_dataset_rows", spy)
    data = _data(500)
    lt.long_train(Tiny(), data, _data(16), steps=5, out_dir=tmp_path, meta={"tag": "r"}, batch_size=4,
                  eval_every=1000, save_every=1000, progress=tmp_path / "p.jsonl", stop_file=tmp_path / "S", log=lambda *_: None)
    first = list(seen)
    ck = torch.load(tmp_path / "r-last.pt", weights_only=False)
    seen.clear()
    lt.long_train(Tiny(), data, _data(16), steps=10, out_dir=tmp_path, meta={"tag": "r"}, batch_size=4, resume=ck,
                  eval_every=1000, save_every=1000, progress=tmp_path / "p.jsonl", stop_file=tmp_path / "S", log=lambda *_: None)
    assert seen[:5] != first


def test_the_teacher_loss_is_the_cross_entropy_against_the_teachers_top_tokens():
    torch.manual_seed(0)
    teacher = Tiny().eval()
    x = torch.from_numpy(_data(4)[:, :-1]).long()
    s = torch.randn(4, x.size(1), 50)
    with torch.no_grad():
        t = teacher(x)[0]
    top, idx = t.topk(8, dim=-1)
    p = torch.softmax(top, -1)
    ref = -(p * torch.log_softmax(s, -1).gather(-1, idx)).sum(-1).mean()
    assert torch.allclose(lt.teacher_loss(teacher, x, s, topk=8), ref, atol=1e-5)


def test_a_kept_teacher_stays_to_the_end_as_a_memory_anchor(tmp_path):
    calls = []

    class Spy(Tiny):
        def forward(self, x, states=None):
            calls.append(1)
            return super().forward(x, states)

    torch.manual_seed(0)
    lt.long_train(Tiny(), _data(), _data(16), steps=20, out_dir=tmp_path, meta={"tag": "t"}, batch_size=8, lr=3e-3,
                  warmup=2, eval_every=20, save_every=20, teacher=Spy(), teacher_weight=0.4, teacher_until=0, teacher_keep=True,
                  progress=tmp_path / "p.jsonl", stop_file=tmp_path / "STOP", log=lambda *_: None)
    assert len(calls) == 20                     # the teacher read every step although teacher_until was 0
    calls.clear()
    lt.long_train(Tiny(), _data(), _data(16), steps=20, out_dir=tmp_path / "b", meta={"tag": "t"}, batch_size=8, lr=3e-3,
                  warmup=2, eval_every=20, save_every=20, teacher=Spy(), teacher_weight=0.4, teacher_until=0,
                  progress=tmp_path / "q.jsonl", stop_file=tmp_path / "STOP", log=lambda *_: None)
    assert not calls                            # without keep and without teacher_until there is no teacher
