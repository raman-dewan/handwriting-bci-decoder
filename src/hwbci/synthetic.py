"""Synthetic "neural" data for tests, CI and smoke runs.

Each character is encoded as a fixed random spatial pattern over channels with
a smooth temporal bump; spikes are Poisson. A decoder that learns the patterns
can read out the text, so decoding quality is verifiable without real data.
"""

from __future__ import annotations

import numpy as np

from .text import VOCAB
from .types import Trial


def make_patterns(n_chars: int, n_channels: int, rng: np.random.Generator) -> np.ndarray:
    """Random non-negative channel patterns, shape (n_chars, n_channels)."""
    pats = rng.gamma(0.6, 1.0, size=(n_chars, n_channels))
    return pats / pats.mean()


def make_trials(
    n_trials: int,
    n_channels: int = 32,
    alphabet: str = "abcde>",
    min_len: int = 3,
    max_len: int = 8,
    bins_per_char: int = 20,
    gain: float = 1.5,
    n_sessions: int = 1,
    drift: float = 0.0,
    seed: int = 0,
) -> list[Trial]:
    """Generate trials; ``drift`` perturbs each session's channel gains (cross-day shift)."""
    assert all(c in VOCAB for c in alphabet)
    rng = np.random.default_rng(seed)
    pats = make_patterns(len(alphabet), n_channels, np.random.default_rng(1234))
    gains = [np.exp(drift * rng.standard_normal(n_channels)) for _ in range(n_sessions)]
    t_bump = np.hanning(bins_per_char)
    trials = []
    for i in range(n_trials):
        sess = i % n_sessions
        text = "".join(rng.choice(list(alphabet), size=rng.integers(min_len, max_len + 1)))
        rate = np.full((bins_per_char * (len(text) + 2), n_channels), 0.1)
        for k, ch in enumerate(text):
            s = bins_per_char * (k + 1)
            rate[s : s + bins_per_char] += gain * t_bump[:, None] * pats[alphabet.index(ch)]
        rate = rate * gains[sess]
        counts = rng.poisson(rate).astype(np.float32)
        trials.append(Trial(counts, text, session=sess, block=sess, condition="synthetic"))
    return trials
