"""Make figures from the logged results in results/ (whatever exists is plotted).

python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from hwbci.text import bootstrap_ci, error_rates

R = Path("results")
F = Path("figures")
F.mkdir(exist_ok=True)
COL = {"base": "#2a6fdb", "bidir": "#d9622b"}


def training_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    found = False
    for ax, split in zip(axes, ["blocks", "trials"], strict=True):
        for kind, label in [("base", "causal GRU"), ("bidir", "bidirectional GRU")]:
            p = R / "runs" / f"{kind}_{split}" / "history.csv"
            if p.exists():
                h = pd.read_csv(p)
                ax.plot(h["step"], h["val_cer"], "o-", color=COL[kind], label=label)
                found = True
        ax.set_title(f"HeldOut{split.capitalize()} (validation)")
        ax.set_xlabel("training step")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("validation CER (%)")
    axes[0].legend(frameon=False)
    if found:
        fig.tight_layout()
        fig.savefig(F / "training_curves.png", dpi=150)
    plt.close(fig)


def per_session() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    found = False
    for ax, split in zip(axes, ["blocks", "trials"], strict=True):
        width = 0.38
        for j, (kind, label) in enumerate([("base", "causal"), ("bidir", "bidirectional")]):
            p = R / "runs" / f"{kind}_{split}" / "test_predictions.json"
            if not p.exists():
                continue
            found = True
            d = pd.DataFrame(json.loads(p.read_text()))
            sess = sorted(d["session"].unique())
            vals, err = [], []
            for s in sess:
                g = d[d["session"] == s]
                cer = error_rates(g["ref"].tolist(), g["hyp"].tolist())["cer"]
                lo, hi = bootstrap_ci(g["ref"].tolist(), g["hyp"].tolist(), n=300)
                vals.append(cer)
                err.append([cer - lo, hi - cer])
            x = [i + (j - 0.5) * width for i in range(len(sess))]
            ax.bar(
                x,
                vals,
                width,
                color=COL[kind],
                label=label,
                yerr=list(zip(*err, strict=True)),
                capsize=2,
            )
            ax.set_xticks(range(len(sess)), [s[3:] for s in sess], rotation=60, fontsize=7)
        ax.set_title(f"HeldOut{split.capitalize()} test, per session")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("greedy CER (%)")
    axes[0].legend(frameon=False)
    if found:
        fig.tight_layout()
        fig.savefig(F / "per_session_cer.png", dpi=150)
    plt.close(fig)


def lm_weight() -> None:
    """Validation CER versus LM weight (ablation of the language-model weight)."""
    files = [R / "lm_decoding" / "tune_val.csv", R / "lm_decoding" / "tune_val_ext.csv"]
    if not files[0].exists():
        return
    d = pd.concat([pd.read_csv(f) for f in files if f.exists()])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for kind, label in [("base", "causal GRU"), ("bidir", "bidirectional GRU")]:
        g = d[d["run"].str.startswith(kind) & (d["decoder"] == "beam + LM") & (d["bonus"] == 2.0)]
        m = g.groupby("lm_weight")["cer"].mean()
        ax.plot(m.index, m.values, "o-", color=COL[kind], label=label)
        raw = d[d["run"].str.startswith(kind) & (d["decoder"] == "beam (no LM)")]["cer"].mean()
        ax.axhline(raw, color=COL[kind], ls=":", lw=1)
    ax.set_xlabel("LM weight (insertion bonus = 2.0)")
    ax.set_ylabel("validation CER (%)")
    ax.set_title("Language-model weight (dotted = no LM)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(F / "lm_weight.png", dpi=150)
    plt.close(fig)


def stability() -> None:
    """Greedy CER against days since the last training day, one line per variant."""
    files = sorted((R / "stability").glob("*.csv"))
    if not files:
        return
    d = pd.concat([pd.read_csv(f) for f in files])
    style = {
        "none": ("no adaptation", "#555555", "-"),
        "session_norm": ("session normalisation (unlabeled)", "#2a6fdb", "-"),
        "block_norm": ("block normalisation (unlabeled)", "#7a4fd0", "-"),
        "day_layer_recal": ("day layer, 20 labeled sentences", "#d9622b", "--"),
        "session_norm+day_layer_recal": ("session norm + day layer (20 labeled)", "#1b9e77", "--"),
    }
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for v, (label, color, ls) in style.items():
        g = d[d["variant"] == v]
        if g.empty:
            continue
        m = g.groupby("days_since_last_train_day")[["cer", "cer_lo", "cer_hi"]].mean()
        ax.errorbar(
            m.index,
            m["cer"],
            yerr=[m["cer"] - m["cer_lo"], m["cer_hi"] - m["cer"]],
            color=color,
            ls=ls,
            marker="o",
            capsize=2,
            label=label,
        )
    ax.set_xlabel("days since the last training session")
    ax.set_ylabel("greedy CER on the later day (%)")
    ax.set_title("Cross-day stability (train on first 3 sessions)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "stability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    stability()
    lm_weight()
    training_curves()
    per_session()
    print("figures written to", F)
