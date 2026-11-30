"""Shared data containers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Trial:
    """One written sentence: binned spike counts (T, channels) plus its text label."""

    x: np.ndarray
    text: str  # dataset-style: '>' = space, '~' = period
    session: int  # index into the list of sessions in date order
    block: int  # recording block number within the session
    condition: str = ""
    idx: int = -1  # sentence index within its session file (0-based, before exclusions)
