"""CTC decoding."""

from __future__ import annotations

import numpy as np

from .text import BLANK, decode


def collapse(ids: list[int]) -> list[int]:
    """CTC collapse rule: merge repeats, then drop blanks."""
    out: list[int] = []
    prev = -1
    for i in ids:
        if i != prev and i != BLANK:
            out.append(i)
        prev = i
    return out


def greedy_decode(log_probs: np.ndarray) -> str:
    """Best-path decoding of a (T, C) array of log-probabilities."""
    return decode(collapse(log_probs.argmax(-1).tolist()))

