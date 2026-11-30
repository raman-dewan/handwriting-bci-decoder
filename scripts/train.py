"""Train a CTC decoder on an official partition and evaluate once on its test set.

python scripts/train.py --config configs/base.yaml
python scripts/train.py --config configs/base.yaml --set steps=200 name=smoke
"""

from __future__ import annotations

import argparse
import json

from hwbci.experiment import load_config, run_official

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
a = ap.parse_args()
print(json.dumps(run_official(load_config(a.config, a.set)), indent=2))
