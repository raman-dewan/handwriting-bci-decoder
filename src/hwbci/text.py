"""Character vocabulary and error-rate metrics.

The dataset writes spaces as ``>`` and periods as ``~`` (the participant wrote
those symbols). Index 0 is reserved for the CTC blank.
"""

from __future__ import annotations

VOCAB = "abcdefghijklmnopqrstuvwxyz>,'?~"
BLANK = 0
N_CLASSES = len(VOCAB) + 1
_CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(VOCAB)}


def encode(text: str) -> list[int]:
    """Map a dataset-style string to class indices (1..N); raises on unknown characters."""
    try:
        return [_CHAR_TO_IDX[c] for c in text]
    except KeyError as e:
        raise ValueError(f"character {e} not in vocabulary") from None


def decode(ids: list[int]) -> str:
    """Map class indices back to a dataset-style string (blanks are skipped)."""
    return "".join(VOCAB[i - 1] for i in ids if i != BLANK)


def to_display(text: str) -> str:
    """Dataset-style string -> readable text (``>`` -> space, ``~`` -> period)."""
    return text.replace(">", " ").replace("~", ".")


def normalize_for_scoring(text: str) -> str:
    """Readable text with periods removed, as the original authors did for CER."""
    return to_display(text).replace(".", "").strip()


def edit_distance(a: list | str, b: list | str) -> int:
    """Levenshtein distance between two sequences (insert/delete/substitute cost 1)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def error_rates(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Corpus-level CER and WER in percent.

    Total edit distance divided by total reference length (not an average of
    per-sentence rates). Inputs are dataset-style strings; periods are ignored.
    """
    c_err = c_len = w_err = w_len = 0
    for r, h in zip(refs, hyps, strict=True):
        r, h = normalize_for_scoring(r), normalize_for_scoring(h)
        c_err += edit_distance(r, h)
        c_len += len(r)
        rw, hw = r.split(), h.split()
        w_err += edit_distance(rw, hw)
        w_len += len(rw)
    return {"cer": 100.0 * c_err / max(c_len, 1), "wer": 100.0 * w_err / max(w_len, 1)}


def bootstrap_ci(
    refs: list[str], hyps: list[str], n: int = 1000, seed: int = 0, metric: str = "cer"
) -> tuple[float, float]:
    """95% bootstrap interval of corpus CER/WER, resampling whole sentences."""
    import numpy as np

    rng = np.random.default_rng(seed)
    per = []
    for r, h in zip(refs, hyps, strict=True):
        r, h = normalize_for_scoring(r), normalize_for_scoring(h)
        if metric == "cer":
            per.append((edit_distance(r, h), len(r)))
        else:
            per.append((edit_distance(r.split(), h.split()), len(r.split())))
    a = np.array(per, dtype=float)
    idx = rng.integers(0, len(a), (n, len(a)))
    vals = 100 * a[idx, 0].sum(1) / np.maximum(a[idx, 1].sum(1), 1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
