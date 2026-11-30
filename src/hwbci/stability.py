"""Cross-day stability experiment.

Train on the earliest ``n_train_sessions`` sessions (date order), then test on every later
session. For each later session the first ``n_cal`` sentences are held back as a *labeled
recalibration* set (used only by variants that say so); every variant is scored on the
same remaining sentences, so numbers are directly comparable.

Variants (what information about the new day each one uses):

* ``none``              - nothing from the new day (global normalisation of the training days).
* ``session_norm``      - unlabeled neural data of the new day (per-session mean/std).
* ``block_norm``        - unlabeled neural data of the new day's block (per-block mean).
* ``day_layer_recal``   - ``n_cal`` *labeled* sentences of the new day to fit a per-day
  linear input layer (rest of the network frozen).
* ``session_norm+day_layer_recal`` - both of the above.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model import CTCDecoder
from .normalize import fit_global, prepare
from .text import bootstrap_ci, error_rates
from .training import TrainConfig, collate, predict, train
from .types import Trial


def recalibrate(
    model: CTCDecoder,
    trials: list[Trial],
    arrays: list[np.ndarray],
    day: int,
    device: str,
    steps: int = 150,
    lr: float = 1e-3,
    seed: int = 0,
) -> None:
    """Fit only day ``day``'s input layer on labeled trials (all other weights frozen)."""
    for p in model.parameters():
        p.requires_grad_(False)
    model.day_w.requires_grad_(True)
    model.day_b.requires_grad_(True)
    with torch.no_grad():  # start from identity, not from whatever a previous call left
        model.day_w[day] = torch.eye(model.day_w.shape[1], device=device)
        model.day_b[day] = 0
    opt = torch.optim.Adam([model.day_w, model.day_b], lr=lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    rng = np.random.default_rng(seed)
    # cuDNN RNN backward needs train mode, so keep train mode but switch dropout off by hand.
    model.train()
    model.in_drop.eval()
    gru_dropout = model.gru.dropout
    model.gru.dropout = 0.0
    for _ in range(steps):
        idx = rng.integers(0, len(arrays), min(8, len(arrays)))
        b = collate([arrays[i] for i in idx], [trials[i].text for i in idx], [day] * len(idx))
        lp, ol = model(b["x"].to(device), b["lengths"].to(device), b["day"].to(device))
        loss = ctc(lp.transpose(0, 1), b["targets"], ol.cpu(), b["target_lengths"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.gru.dropout = gru_dropout
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)


def score_sessions(
    model: CTCDecoder,
    test_trials: list[Trial],
    arrays: list[np.ndarray],
    device: str,
    n_boot: int = 500,
) -> dict[int, dict[str, float]]:
    """Per-session CER/WER with a bootstrap interval."""
    hyps = predict(model, test_trials, arrays, device)
    out = {}
    for s in sorted({t.session for t in test_trials}):
        ix = [i for i, t in enumerate(test_trials) if t.session == s]
        refs = [test_trials[i].text for i in ix]
        hs = [hyps[i] for i in ix]
        lo, hi = bootstrap_ci(refs, hs, n=n_boot)
        out[s] = {**error_rates(refs, hs), "cer_lo": lo, "cer_hi": hi, "n": len(ix)}
    return out


def split_days(
    trials: list[Trial], n_train_sessions: int, n_cal: int, val_frac: float = 0.08, seed: int = 0
):
    """-> (train, val, cal, test) with cal/test from the later sessions (cal = first n_cal)."""
    rng = np.random.default_rng(seed)
    early = [t for t in trials if t.session < n_train_sessions]
    is_val = rng.random(len(early)) < val_frac
    train_t = [t for t, v in zip(early, is_val, strict=True) if not v]
    val_t = [t for t, v in zip(early, is_val, strict=True) if v]
    cal: list[Trial] = []
    test: list[Trial] = []
    for s in sorted({t.session for t in trials if t.session >= n_train_sessions}):
        sess = sorted((t for t in trials if t.session == s), key=lambda t: t.idx)
        cal += sess[:n_cal]
        test += sess[n_cal:]
    return train_t, val_t, cal, test


VARIANTS = {
    # name: (training norm mode, per-day layer in model, recalibrate on new day)
    "none": ("global", False, False),
    "session_norm": ("session", False, False),
    "block_norm": ("block", False, False),
    "day_layer_recal": ("global", True, True),
    "session_norm+day_layer_recal": ("session", True, True),
}


def run_variant(
    name: str,
    base_cfg: TrainConfig,
    trials: list[Trial],
    n_total_sessions: int,
    n_train_sessions: int = 3,
    n_cal: int = 20,
    device: str = "cpu",
    log=print,
) -> list[dict]:
    """Train one variant on the early days, score every later day. Returns result rows."""
    mode, day_layer, recal = VARIANTS[name]
    cfg = dataclasses.replace(base_cfg, use_day_layer=day_layer)
    tr, va, cal, te = split_days(trials, n_train_sessions, n_cal, seed=cfg.seed)
    stats = fit_global(tr)
    a_tr, a_va = prepare(tr, mode, stats, cfg.bin_size), prepare(va, mode, stats, cfg.bin_size)
    model, _ = train(cfg, tr, a_tr, va, a_va, n_days=n_total_sessions, device=device, log=log)
    Path("runs").mkdir(exist_ok=True)
    torch.save(
        model.state_dict(), Path("runs") / f"stability_{name.replace('+', '_')}_s{cfg.seed}.pt"
    )
    a_te = prepare(te, mode, stats, cfg.bin_size)
    rows: list[dict] = []
    if recal:
        a_cal = prepare(cal, mode, stats, cfg.bin_size)
        base_state = {k: v.clone() for k, v in model.state_dict().items()}
        res: dict[int, dict] = {}
        for s in sorted({t.session for t in te}):
            model.load_state_dict(base_state)
            ci = [i for i, t in enumerate(cal) if t.session == s]
            recalibrate(
                model, [cal[i] for i in ci], [a_cal[i] for i in ci], s, device, seed=cfg.seed
            )
            ti = [i for i, t in enumerate(te) if t.session == s]
            res.update(score_sessions(model, [te[i] for i in ti], [a_te[i] for i in ti], device))
    else:
        res = score_sessions(model, te, a_te, device)
    for s, r in res.items():
        rows.append({"variant": name, "seed": cfg.seed, "session": s, **r})
    return rows
