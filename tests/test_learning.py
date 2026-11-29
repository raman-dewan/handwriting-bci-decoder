"""A small model must learn to decode characters from the synthetic neural data."""

import numpy as np
import torch

from hwbci.model import CTCDecoder
from hwbci.synthetic import make_trials
from hwbci.training import TrainConfig, bin_trial, evaluate, train


def _arrays(trials, bin_size):
    return [bin_trial(t.x, bin_size) for t in trials]


def test_model_shapes():
    m = CTCDecoder(n_in=8, hidden=16, layers=1, stride=2, n_days=2)
    lp, ol = m(torch.randn(3, 21, 8), torch.tensor([21, 10, 4]), torch.tensor([0, 1, 0]))
    assert lp.shape == (3, 10, 32)
    assert ol.tolist() == [10, 5, 2]
    assert torch.allclose(lp.exp().sum(-1), torch.ones(3, 10), atol=1e-4)


def test_day_layer_starts_as_identity():
    m = CTCDecoder(n_in=4, hidden=8, layers=1, smooth_sd=0, n_days=3)
    assert torch.equal(m.day_w[1], torch.eye(4))


def test_learns_synthetic_characters():
    cfg = TrainConfig(
        hidden=64,
        layers=1,
        stride=2,
        bin_size=2,
        steps=400,
        batch_size=16,
        lr=4e-3,
        white_sd=0.0,
        offset_sd=0.0,
        walk_sd=0.0,
        dropout=0.0,
        eval_every=400,
    )
    tr = make_trials(200, seed=1)
    te = make_trials(40, seed=2)
    model, _ = train(cfg, tr, _arrays(tr, 2), n_days=1, log=lambda *_: None)
    res = evaluate(model, te, _arrays(te, 2), "cpu")
    # predicting nothing gives CER 100; a model that learned the patterns is far below
    assert res["cer"] < 25.0, res


def test_augment_is_seeded_and_shape_preserving():
    from hwbci.training import augment

    x = torch.zeros(2, 10, 4)
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    a = augment(x, 0.5, 0.5, 0.1, g1)
    b = augment(x, 0.5, 0.5, 0.1, g2)
    assert a.shape == x.shape and torch.equal(a, b) and not torch.equal(a, x)
    np.testing.assert_array_equal(augment(x, 0, 0, 0, g1).numpy(), x.numpy())
