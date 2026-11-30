import numpy as np
import torch

from hwbci.model import CTCDecoder
from hwbci.stability import recalibrate, split_days
from hwbci.synthetic import make_trials
from hwbci.training import TrainConfig, train


def _trials():
    ts = make_trials(60, n_sessions=4, drift=0.3, seed=0)
    for i, t in enumerate(ts):
        t.idx = i // 4
    return ts


def test_split_days_is_disjoint_and_chronological():
    ts = _trials()
    tr, va, cal, te = split_days(ts, n_train_sessions=2, n_cal=3)
    assert {t.session for t in tr + va} == {0, 1}
    assert {t.session for t in cal + te} == {2, 3}
    ids = lambda xs: {id(t) for t in xs}  # noqa: E731
    assert not (ids(tr) | ids(va)) & (ids(cal) | ids(te)) and not ids(cal) & ids(te)
    for s in (2, 3):
        c = [t.idx for t in cal if t.session == s]
        e = [t.idx for t in te if t.session == s]
        assert len(c) == 3 and max(c) < min(e)  # recalibration comes from the start of the day


def test_recalibrate_changes_only_the_target_days_layer():
    ts = _trials()
    arrays = [t.x for t in ts]
    m = CTCDecoder(n_in=32, hidden=16, layers=1, n_days=4)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    sel = [i for i, t in enumerate(ts) if t.session == 3][:6]
    recalibrate(m, [ts[i] for i in sel], [arrays[i] for i in sel], 3, "cpu", steps=5)
    after = m.state_dict()
    assert not torch.equal(before["day_w"][3], after["day_w"][3])
    for d in (0, 1, 2):
        assert torch.equal(before["day_w"][d], after["day_w"][d])
    assert torch.equal(before["gru.weight_ih_l0"], after["gru.weight_ih_l0"])
    assert all(p.requires_grad for p in m.parameters())


def test_training_with_day_layer_runs():
    ts = _trials()
    cfg = TrainConfig(hidden=16, layers=1, steps=5, batch_size=4, use_day_layer=True, eval_every=5)
    arrays = [t.x for t in ts]
    model, hist = train(cfg, ts, arrays, n_days=4, log=lambda *_: None)
    assert np.isfinite(hist[-1]["loss"])


def test_recalibrate_backward_works_on_gpu_if_available():
    if not torch.cuda.is_available():
        return
    ts = _trials()
    arrays = [t.x for t in ts]
    m = CTCDecoder(n_in=32, hidden=16, layers=2, n_days=4, dropout=0.2).cuda()
    sel = [i for i, t in enumerate(ts) if t.session == 3][:6]
    recalibrate(m, [ts[i] for i in sel], [arrays[i] for i in sel], 3, "cuda", steps=2)
    assert m.gru.dropout == 0.2  # restored afterwards
    assert not m.training
