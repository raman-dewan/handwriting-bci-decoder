"""Save a finished run's test log-probabilities to runs/<name>_test_logprobs.npz.

python scripts/dump_logprobs.py --name base_blocks
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from hwbci.data import load_all
from hwbci.experiment import official_split, save_logprobs, split_config
from hwbci.normalize import prepare
from hwbci.training import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
ck = torch.load(Path("runs") / f"{a.name}.pt", weights_only=False, map_location=a.device)
tc, extra = split_config(ck["cfg"])
names, trials = load_all()
_, va, te = official_split(names, trials, extra["split"], seed=tc.seed)
del trials
model = build_model(tc, 192, len(names)).to(a.device)
model.load_state_dict(ck["model"])
mode = extra["norm_mode"]
save_logprobs(
    model,
    va,
    prepare(va, mode, ck["stats"], tc.bin_size),
    a.device,
    Path("runs") / f"{a.name}_val_logprobs.npz",
)
if extra.get("final"):  # the test partition is only touched by runs marked final
    save_logprobs(
        model,
        te,
        prepare(te, mode, ck["stats"], tc.bin_size),
        a.device,
        Path("runs") / f"{a.name}_test_logprobs.npz",
    )
print("saved", a.name)
