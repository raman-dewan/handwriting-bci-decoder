"""Collect final runs (those with test metrics) into results/summary.csv and a markdown table.

python scripts/summarize.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from hwbci.text import bootstrap_ci, error_rates

rows = []
for d in sorted(Path("results/runs").glob("*")):
    s = d / "summary.json"
    p = d / "test_predictions.json"
    if not (s.exists() and p.exists()):
        continue
    j = json.loads(s.read_text())
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    if j.get("test") is None or not cfg.get("final"):
        continue  # tuning runs are never reported as results
    pr = json.loads(p.read_text())
    refs, hyps = [x["ref"] for x in pr], [x["hyp"] for x in pr]
    lo, hi = bootstrap_ci(refs, hyps, n=1000)
    wlo, whi = bootstrap_ci(refs, hyps, n=1000, metric="wer")
    r = error_rates(refs, hyps)
    rows.append(
        {
            "run": j["name"],
            "seed": j["seed"],
            "partition": j["split"],
            "n_test": j["n_test"],
            "params": j["n_params"],
            "val_cer": round(j["val"]["cer"], 2),
            "test_cer": round(r["cer"], 2),
            "cer_95ci": f"{lo:.1f}-{hi:.1f}",
            "test_wer": round(r["wer"], 2),
            "wer_95ci": f"{wlo:.1f}-{whi:.1f}",
            "commit": j["git_commit"],
        }
    )
df = pd.DataFrame(rows)
df.to_csv("results/summary.csv", index=False)


def md(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(frame.columns) + " |\n|" + "---|" * len(frame.columns) + "\n"
    return head + "".join(
        "| " + " | ".join(map(str, r)) + " |\n" for r in frame.itertuples(index=False)
    )


print(md(df))


def pm(s: pd.Series) -> str:
    """mean +- sample SD over seeds ("-" when there is only one seed)."""
    return f"{s.mean():.1f} +- {s.std(ddof=1):.1f}" if len(s) > 1 else f"{s.mean():.1f} (1 seed)"


def lm_tables() -> None:
    """Raw vs LM-assisted test results, mean +- SD over training seeds (separate rows)."""
    files = sorted(Path("results/lm_decoding").glob("test_*.csv"))
    if not files:
        return
    d = pd.concat([pd.read_csv(f) for f in files])
    d["model"] = d["run"].str.replace(r"_s\d+$", "", regex=True)
    out = []
    for (model, dec), g in d.groupby(["model", "decoder"], sort=False):
        n = len(g)
        out.append(
            {
                "model": model,
                "decoder": dec,
                "seeds": n,
                "CER %": pm(g.cer),
                "WER %": pm(g.wer),
            }
        )
    t = pd.DataFrame(out)
    t.to_csv("results/main_results.csv", index=False)
    print("\n" + md(t))
    Path("results/main_results.md").write_text(md(t))


lm_tables()


def ablations() -> None:
    """Ablation table (raw greedy decoding, HeldOutBlocks, seed 0) next to the 3-seed base model."""
    rows = []
    for d in sorted(Path("results/runs").glob("abl_*")):
        s, c = d / "summary.json", d / "config.yaml"
        if not s.exists():
            continue
        j, cfg = json.loads(s.read_text()), yaml.safe_load(c.read_text())
        if j.get("test") is None:
            continue
        rows.append(
            {
                "run": j["name"],
                "bin_size": cfg["bin_size"],
                "stride": cfg["stride"],
                "step_ms": 10 * cfg["bin_size"] * cfg["stride"],
                "hidden": cfg["hidden"],
                "augmentation": "no" if cfg["white_sd"] == 0 else "yes",
                "params": j["n_params"],
                "val_cer": round(j["val"]["cer"], 1),
                "test_cer": round(j["test"]["cer"], 1),
                "test_wer": round(j["test"]["wer"], 1),
            }
        )
    base = [
        json.loads(p.read_text())
        for p in sorted(Path("results/runs").glob("base_blocks*/summary.json"))
    ]
    if base:
        rows.insert(
            0,
            {
                "run": "base (mean of 3 seeds)",
                "bin_size": 2,
                "stride": 4,
                "step_ms": 80,
                "hidden": 256,
                "augmentation": "yes",
                "params": base[0]["n_params"],
                "val_cer": round(sum(b["val"]["cer"] for b in base) / len(base), 1),
                "test_cer": round(sum(b["test"]["cer"] for b in base) / len(base), 1),
                "test_wer": round(sum(b["test"]["wer"] for b in base) / len(base), 1),
            },
        )
    if rows:
        t = pd.DataFrame(rows)
        t.to_csv("results/ablations.csv", index=False)
        Path("results/ablations.md").write_text(md(t))
        print("\n" + md(t))


ablations()
