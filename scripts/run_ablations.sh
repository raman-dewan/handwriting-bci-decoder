#!/usr/bin/env bash
# Ablations of the causal base model on the HeldOutBlocks partition (seed 0).
# Configurations are frozen before running; results are reported, not used to re-select the base model.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { name=$1; shift; python scripts/train.py --config configs/base.yaml --set name="$name" final=true "$@"; }
run abl_noaug white_sd=0 offset_sd=0 walk_sd=0 aug_warmup=0
run abl_bin1 bin_size=1 stride=8
run abl_bin4 bin_size=4 stride=2
run abl_h128 hidden=128
run abl_h512 hidden=512
