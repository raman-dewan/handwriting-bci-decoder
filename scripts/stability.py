"""Cross-day stability experiment: train on the earliest sessions, test on every later day.

    python scripts/stability.py --variants none session_norm block_norm day_layer_recal \
        session_norm+day_layer_recal --seed 0

Writes results/stability/<variant>_seed<k>.csv (one row per later session). Test sessions
here are *later days only*; the official partitions are not used. See hwbci.stability for
what information each variant uses.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from hwbci.data import load_all, session_date
from hwbci.experiment import load_config, split_config
from hwbci.stability import VARIANTS, run_variant

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/stability.yaml")
ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-train-sessions", type=int, default=3)
ap.add_argument("--n-cal", type=int, default=20)
ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
a = ap.parse_args()

cfg, extra = split_config({**load_config(a.config, a.set), "seed": a.seed})
device = "cuda" if torch.cuda.is_available() else "cpu"
names, trials = load_all()
dates = [session_date(n) for n in names]
last_train = dates[a.n_train_sessions - 1]
out = Path("results/stability")
out.mkdir(parents=True, exist_ok=True)
for v in a.variants:
    rows = run_variant(
        v,
        cfg,
        trials,
        len(names),
        a.n_train_sessions,
        a.n_cal,
        device,
        log=lambda r, v=v: print(v, r, flush=True),
    )
    for r in rows:
        r["session_name"] = names[r["session"]]
        r["days_since_last_train_day"] = (dates[r["session"]] - last_train).days
        r["days_since_first_train_day"] = (dates[r["session"]] - dates[0]).days
        r["n_train_sessions"] = a.n_train_sessions
        r["n_cal"] = a.n_cal
    pd.DataFrame(rows).to_csv(out / f"{v.replace('+', '_')}_seed{a.seed}.csv", index=False)
    print(
        pd.DataFrame(rows)[["variant", "session_name", "cer", "wer"]]
        .round(1)
        .to_string(index=False)
    )
