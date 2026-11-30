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


def _lse(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    m = max(a, b)
    return m + float(np.log(np.exp(a - m) + np.exp(b - m)))


def beam_search(
    log_probs: np.ndarray,
    lm=None,
    lm_weight: float = 0.0,
    insertion_bonus: float = 0.0,
    beam_width: int = 16,
    prune: float = 1e-3,
) -> str:
    """CTC prefix beam search, optionally fused with a character n-gram LM.

    Every time a *new character* is appended to a prefix, the score gains
    ``lm_weight * log P_LM(char | prefix) + insertion_bonus``. With ``lm=None`` and zero
    weights this is plain CTC prefix beam search (a better-than-greedy raw decoder).
    Characters whose per-step probability is below ``prune`` are not extended.
    """
    neg = -np.inf
    # beams: prefix(tuple of ids) -> [log p_blank, log p_nonblank] (LM/bonus already included)
    beams: dict[tuple[int, ...], list[float]] = {(): [0.0, neg]}
    for t in range(log_probs.shape[0]):
        lp = log_probs[t]
        cand = np.flatnonzero(lp > np.log(prune))
        nxt: dict[tuple[int, ...], list[float]] = {}

        def add(prefix, pb=neg, pnb=neg, nxt=nxt):
            cur = nxt.setdefault(prefix, [neg, neg])
            cur[0] = _lse(cur[0], pb)
            cur[1] = _lse(cur[1], pnb)

        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            for c in cand:
                p = float(lp[c])
                if c == BLANK:
                    add(prefix, pb=total + p)
                    continue
                last = prefix[-1] if prefix else None
                new = (*prefix, int(c))
                bonus = insertion_bonus
                if lm is not None and lm_weight:
                    bonus += lm_weight * float(np.log(lm.dist(prefix)[c]))
                if c == last:
                    add(new, pnb=pb + p + bonus)  # repeat only counts after a blank
                    add(prefix, pnb=pnb + p)  # collapse into the same character
                else:
                    add(new, pnb=total + p + bonus)
        beams = dict(sorted(nxt.items(), key=lambda kv: -_lse(*kv[1]))[:beam_width])
    best = max(beams.items(), key=lambda kv: _lse(*kv[1]))[0]
    return decode(list(best))
