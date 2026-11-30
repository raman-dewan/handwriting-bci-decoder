"""Make a short GIF replaying one held-out sentence: neural raster + decoded text appearing.

    python scripts/make_demo.py --name base_blocks --out figures/demo.gif

Uses the raw (greedy) decoder so every character has a well-defined emission time.
Only sentences from the official *test* partition of the chosen run are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from hwbci.data import load_all
from hwbci.experiment import official_split, split_config
from hwbci.normalize import bin_counts, prepare
from hwbci.text import BLANK, VOCAB, normalize_for_scoring, to_display
from hwbci.training import build_model, collate

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="base_blocks")
ap.add_argument(
    "--index", type=int, default=-1, help="test sentence index (-1: pick a mid-length one)"
)
ap.add_argument("--out", type=Path, default=Path("figures/demo.gif"))
ap.add_argument("--frames", type=int, default=70)
a = ap.parse_args()

ck = torch.load(Path("runs") / f"{a.name}.pt", weights_only=False, map_location="cpu")
tc, extra = split_config(ck["cfg"])
names, trials = load_all()
_, _, te = official_split(names, trials, extra.get("split", "HeldOutBlocks"), seed=tc.seed)
lens = np.array([len(t.text) for t in te])
i = a.index if a.index >= 0 else int(np.argsort(np.abs(lens - 45))[0])
t = te[i]
x = prepare([t], extra.get("norm_mode", "block"), ck["stats"], tc.bin_size)[0]
model = build_model(tc, 192, len(names))
model.load_state_dict(ck["model"])
model.eval()
b = collate([x], None, [t.session])
with torch.no_grad():
    lp, ol = model(b["x"], b["lengths"], b["day"])
path = lp[0, : int(ol[0])].argmax(-1).numpy()
emit, prev = [], BLANK
for step, c in enumerate(path):
    if c != BLANK and c != prev:
        emit.append((step, VOCAB[c - 1]))
    prev = c
step_ms = 10 * tc.bin_size * tc.stride
raster = bin_counts(t.x.astype(np.float32), tc.bin_size * tc.stride).T  # (192, steps)
n_steps = raster.shape[1]
truth = to_display(t.text)
fig, (ax_r, ax_t) = plt.subplots(2, 1, figsize=(7, 4.2), gridspec_kw={"height_ratios": [3, 2]})
ax_r.imshow(raster, aspect="auto", cmap="gray_r", vmax=np.percentile(raster, 99.5))
ax_r.set_ylabel("electrode")
ax_r.set_xlabel(f"time ({step_ms} ms steps)")
cursor = ax_r.axvline(0, color="#d9622b", lw=1.5)
ax_t.axis("off")
ax_t.text(0, 0.95, "true sentence", fontsize=8, color="gray", va="top", transform=ax_t.transAxes)
ax_t.text(0, 0.82, truth, fontsize=10, va="top", wrap=True, transform=ax_t.transAxes)
ax_t.text(
    0,
    0.45,
    "decoded (raw, greedy CTC)",
    fontsize=8,
    color="gray",
    va="top",
    transform=ax_t.transAxes,
)
dec = ax_t.text(
    0, 0.32, "", fontsize=10, va="top", wrap=True, color="#2a6fdb", transform=ax_t.transAxes
)
fig.suptitle("Attempted handwriting -> text (held-out sentence)", fontsize=10)
fig.tight_layout()
marks = np.linspace(0, n_steps, a.frames)


def update(k):
    pos = marks[k]
    cursor.set_xdata([pos, pos])
    text = "".join(c for s, c in emit if s <= pos)
    dec.set_text(to_display(text) + "|")
    return cursor, dec


anim = FuncAnimation(fig, update, frames=a.frames, blit=False)
a.out.parent.mkdir(exist_ok=True)
anim.save(a.out, writer=PillowWriter(fps=12), dpi=70)
final = "".join(c for _, c in emit)
print(
    f"saved {a.out} ({a.out.stat().st_size / 1e6:.2f} MB); true={truth!r}\ndecoded={to_display(final)!r}"
)
print("scored text:", normalize_for_scoring(t.text) == normalize_for_scoring(final))
