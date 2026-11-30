"""Re-evaluate a saved run's checkpoint on its official test partition (greedy decoding).

python scripts/evaluate.py --name base_blocks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from hwbci.data import load_all
from hwbci.experiment import official_split, split_config
from hwbci.normalize import prepare
from hwbci.text import error_rates
from hwbci.training import build_model, predict

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

ck = torch.load(Path("runs") / f"{a.name}.pt", weights_only=False, map_location=a.device)
cfg = ck["cfg"]
tc, extra = split_config(cfg)
names, trials = load_all()
_, _, te = official_split(names, trials, extra.get("split", "HeldOutBlocks"), seed=tc.seed)
arrays = prepare(te, extra.get("norm_mode", "block"), ck["stats"], tc.bin_size)
model = build_model(tc, 192, len(names)).to(a.device)
model.load_state_dict(ck["model"])
hyps = predict(model, te, arrays, a.device)
res = error_rates([t.text for t in te], hyps)
print(json.dumps({"name": a.name, "n_test": len(te), **res}, indent=2))
print(yaml.safe_dump({"example_ref": te[0].text, "example_hyp": hyps[0]}))
