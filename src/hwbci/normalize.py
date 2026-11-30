"""Input normalisation and binning of spike counts (memory-lean).

Modes (``mode``):

* ``global``  - one mean/std per channel from the *training* trials, applied everywhere.
  Uses nothing from the test day.
* ``session`` - per-session mean/std computed from that session's own trials.
  Uses *unlabeled* neural data from the (test) day, but no text labels.
* ``block``   - per-block mean (slow-drift removal inside a session, like the original
  authors' block-mean subtraction) and a global per-channel std from training trials.
  Also uses unlabeled data from the block being decoded.

Statistics never use text labels. Binning (mean over ``bin_size`` 10 ms bins) is
affine-commuting with normalisation, so binning first and normalising after is
equivalent; arrays are stored as float16 to fit in 5 GB of RAM.
"""

from __future__ import annotations

import numpy as np

from .types import Trial

MODES = ("global", "session", "block")
EPS = 1e-3


def bin_counts(x: np.ndarray, bin_size: int) -> np.ndarray:
    """Average ``bin_size`` consecutive 10 ms bins (trailing partial bin dropped)."""
    if bin_size == 1:
        return x
    n = x.shape[0] // bin_size
    return x[: n * bin_size].reshape(n, bin_size, -1).mean(1)


def moments(trials: list[Trial]) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over all bins of ``trials`` without stacking them."""
    s = s2 = 0.0
    n = 0
    for t in trials:
        x = t.x.astype(np.float64)
        s = s + x.sum(0)
        s2 = s2 + (x**2).sum(0)
        n += len(x)
    mean = s / n
    return mean.astype(np.float32), (np.sqrt(np.maximum(s2 / n - mean**2, 0)) + EPS).astype(
        np.float32
    )


def fit_global(train_trials: list[Trial]) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over all training bins."""
    return moments(train_trials)


def prepare(
    trials: list[Trial],
    mode: str,
    global_stats: tuple[np.ndarray, np.ndarray],
    bin_size: int = 2,
) -> list[np.ndarray]:
    """Return binned + normalised float16 arrays (one per trial) under the chosen mode."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    g_mean, g_std = global_stats
    if mode == "global":
        stats = {i: (g_mean, g_std) for i in range(len(trials))}
    else:
        key = (lambda t: t.session) if mode == "session" else (lambda t: (t.session, t.block))
        groups: dict = {}
        for i, t in enumerate(trials):
            groups.setdefault(key(t), []).append(i)
        stats = {}
        for idx in groups.values():
            mean, std = moments([trials[i] for i in idx])
            for i in idx:
                stats[i] = (mean, std if mode == "session" else g_std)
    out = []
    for i, t in enumerate(trials):
        mean, std = stats[i]
        out.append(((bin_counts(t.x.astype(np.float32), bin_size) - mean) / std).astype(np.float16))
    return out
