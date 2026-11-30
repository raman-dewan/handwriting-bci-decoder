"""Character n-gram language model (interpolated absolute discounting) with numpy storage.

Symbols are the dataset vocabulary (indices 1..31, see :mod:`hwbci.text`); index 0 is the
sentence-boundary symbol used as left padding. All k-grams are packed into integers
(base 32) and stored as sorted arrays, so a large corpus fits in a few hundred MB.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .text import VOCAB, encode

B = 32  # packing base (> number of symbols)
V = len(VOCAB) + 1  # symbol ids 0..V-1 (0 = boundary)
_ALLOWED = set(VOCAB)


def clean_text(line: str) -> list[str]:
    """Raw English text -> list of dataset-style sentences (lowercase, ``>`` space, ``~`` period)."""
    line = line.lower().replace("’", "'").replace("`", "'")
    line = re.sub(r"\s@(.)@\s", r"\1", line)  # wikitext number punctuation
    line = re.sub(r"\s+(['.,?!;:])", r"\1", line)  # undo WikiText token spacing
    sentences = re.split(r"(?<=[.!?])\s+", line.strip())
    out = []
    for s in sentences:
        s = s.replace("!", "?").replace(";", ",").replace(":", ",")
        s = re.sub(r"[^a-z .,'?]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        s = s.replace(".", "~").replace(" ", ">")
        if len(s) >= 3 and all(c in _ALLOWED for c in s):
            out.append(s)
    return out


class CharNGram:
    """Interpolated absolute-discount n-gram over the handwriting vocabulary."""

    def __init__(self, order: int = 6, discount: float = 0.75) -> None:
        self.order = order
        self.discount = discount
        self.keys: list[np.ndarray] = []  # keys[k-1]: sorted packed k-grams
        self.counts: list[np.ndarray] = []
        self.ctx_keys: list[np.ndarray] = []  # sorted packed (k-1)-contexts
        self.ctx_total: list[np.ndarray] = []
        self.ctx_types: list[np.ndarray] = []
        self._cache: dict[tuple[int, ...], np.ndarray] = {}

    def fit(self, sentences, chunk: int = 50_000) -> CharNGram:
        """Count k-grams for k=1..order over an iterable of dataset-style sentences.

        Sentences are padded with ``order - 1`` boundary symbols on the left and one on the
        right; k-grams never span two sentences. Counting is chunked to bound memory.
        """
        lut = np.zeros(256, dtype=np.int64)
        for i, c in enumerate(VOCAB):
            lut[ord(c)] = i + 1
        keys_acc: list[np.ndarray | None] = [None] * self.order
        cnt_acc: list[np.ndarray | None] = [None] * self.order
        buf: list[str] = []

        def flush() -> None:
            if not buf:
                return
            pad = self.order - 1
            lens = np.array([len(x) + self.order for x in buf])
            stream = "".join("\0" * pad + x + "\0" for x in buf)
            ids = lut[np.frombuffer(stream.encode("latin1"), dtype=np.uint8)]
            ends = np.cumsum(lens)
            block_end = np.repeat(ends, lens)
            pos = np.arange(len(ids))
            for k in range(1, self.order + 1):
                n_w = len(ids) - k + 1
                code = np.zeros(n_w, dtype=np.int64)
                for j in range(k):
                    code = code * B + ids[j : j + n_w]
                valid = (pos[:n_w] + k) <= block_end[:n_w]
                keys, counts = np.unique(code[valid], return_counts=True)
                if keys_acc[k - 1] is None:
                    keys_acc[k - 1], cnt_acc[k - 1] = keys, counts.astype(np.int64)
                else:
                    allk = np.concatenate([keys_acc[k - 1], keys])
                    allc = np.concatenate([cnt_acc[k - 1], counts])
                    uk, inv = np.unique(allk, return_inverse=True)
                    keys_acc[k - 1] = uk
                    cnt_acc[k - 1] = np.bincount(inv, weights=allc).astype(np.int64)
            buf.clear()

        for sent in sentences:
            buf.append(sent)
            if len(buf) >= chunk:
                flush()
        flush()
        for k in range(1, self.order + 1):
            keys, counts = keys_acc[k - 1], cnt_acc[k - 1]
            self.keys.append(keys)
            self.counts.append(counts)
            ck, start = np.unique(keys // B, return_index=True)
            self.ctx_keys.append(ck)
            self.ctx_total.append(np.add.reduceat(counts, start).astype(np.int64))
            self.ctx_types.append(np.diff(np.append(start, len(keys))).astype(np.int64))
        self._cache.clear()
        return self

    @staticmethod
    def _lookup(sorted_keys: np.ndarray, q: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(sorted_keys, q)
        pos = np.minimum(pos, len(sorted_keys) - 1)
        return pos, sorted_keys[pos] == q

    def dist(self, hist: tuple[int, ...]) -> np.ndarray:
        """P(next symbol | history) as a length-V array. ``hist`` holds symbol ids (0 = boundary)."""
        h = tuple(hist[-(self.order - 1) :]) if self.order > 1 else ()
        h = (0,) * (self.order - 1 - len(h)) + h
        if h in self._cache:
            return self._cache[h]
        p = np.full(V, 1.0 / V)
        for k in range(1, self.order + 1):
            ctx = h[len(h) - (k - 1) :] if k > 1 else ()
            code = 0
            for s in ctx:
                code = code * B + s
            pos, ok = self._lookup(self.ctx_keys[k - 1], np.array([code]))
            if not ok[0]:
                continue
            total = self.ctx_total[k - 1][pos[0]]
            types = self.ctx_types[k - 1][pos[0]]
            q = code * B + np.arange(V)
            kp, kok = self._lookup(self.keys[k - 1], q)
            c = np.where(kok, self.counts[k - 1][kp], 0)
            d = self.discount
            p = np.maximum(c - d, 0) / total + d * types / total * p
        self._cache[h] = p
        if len(self._cache) > 200_000:
            self._cache.clear()
        return p

    def log_prob(self, text: str) -> float:
        """Total log-probability of a dataset-style sentence (no end-of-sentence term)."""
        ids = encode(text)
        hist: tuple[int, ...] = ()
        lp = 0.0
        for i in ids:
            lp += float(np.log(self.dist(hist)[i]))
            hist = (*hist, i)
        return lp

    def perplexity_per_char(self, sentences: list[str]) -> float:
        n = sum(len(s) for s in sentences)
        return float(np.exp(-sum(self.log_prob(s) for s in sentences) / n))

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            order=self.order,
            discount=self.discount,
            **{
                f"{n}_{k}": getattr(self, n)[k]
                for n in ("keys", "counts", "ctx_keys", "ctx_total", "ctx_types")
                for k in range(self.order)
            },
        )

    @classmethod
    def load(cls, path: Path) -> CharNGram:
        z = np.load(path)
        lm = cls(int(z["order"]), float(z["discount"]))
        for n in ("keys", "counts", "ctx_keys", "ctx_total", "ctx_types"):
            setattr(lm, n, [z[f"{n}_{k}"] for k in range(lm.order)])
        return lm
