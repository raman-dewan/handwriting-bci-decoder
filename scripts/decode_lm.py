"""Raw vs language-model-assisted decoding from saved log-probabilities.

    # 1) tune LM weight / insertion bonus on VALIDATION log-probs of one or more runs
    python scripts/decode_lm.py tune --names base_blocks bidir_blocks
    # 2) apply the chosen setting once to the TEST log-probs
    python scripts/decode_lm.py test --names base_blocks --lm-weight 0.5 --bonus 0.5

Raw decoders (greedy, plain beam search) and LM-assisted decoding are reported in separate rows.
"""

from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from hwbci.ctc import beam_search, greedy_decode
from hwbci.lm import CharNGram
from hwbci.text import error_rates

LM_PATH = Path("data/lm_char.npz")
_LM = None


def _init(path: str) -> None:
    global _LM
    _LM = CharNGram.load(Path(path))


def _decode(args):
    lp, w, bonus, width = args
    lp = lp.astype(np.float32)
    if w is None:
        return greedy_decode(lp)
    return beam_search(
        lp, lm=_LM if w > 0 else None, lm_weight=w, insertion_bonus=bonus, beam_width=width
    )


def load(name: str, which: str):
    z = np.load(Path("runs") / f"{name}_{which}_logprobs.npz")
    n = len(z["refs"])
    return [z[f"lp_{i}"] for i in range(n)], z["refs"].tolist()


def run(lps, refs, w, bonus, width, procs):
    with Pool(procs, initializer=_init, initargs=(str(LM_PATH),)) as p:
        hyps = p.map(_decode, [(lp, w, bonus, width) for lp in lps], chunksize=4)
    return hyps, error_rates(refs, hyps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "test"])
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--lm-weight", type=float)
    ap.add_argument("--bonus", type=float, default=0.0)
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="results/lm_decoding")
    ap.add_argument("--weights", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0, 1.5])
    ap.add_argument("--bonuses", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--tag", default="", help="suffix for the tuning CSV name")
    ap.add_argument(
        "--no-baselines", action="store_true", help="skip greedy / beam-without-LM rows"
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.mode == "tune":
        grid = [] if a.no_baselines else [(None, 0.0), (0.0, 0.0)]
        grid += list(itertools.product(a.weights, a.bonuses))
        for name in a.names:
            lps, refs = load(name, "val")
            for w, b in grid:
                _, r = run(lps, refs, w, b, a.beam, a.procs)
                label = "greedy" if w is None else ("beam (no LM)" if w == 0 else "beam + LM")
                rows.append({"run": name, "decoder": label, "lm_weight": w, "bonus": b, **r})
                print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / f"tune_val{a.tag}.csv", index=False)
    else:
        for name in a.names:
            lps, refs = load(name, "test")
            for label, w, b in [
                ("greedy", None, 0.0),
                ("beam (no LM)", 0.0, 0.0),
                ("beam + LM", a.lm_weight, a.bonus),
            ]:
                hyps, r = run(lps, refs, w, b, a.beam, a.procs)
                rows.append({"run": name, "decoder": label, "lm_weight": w, "bonus": b, **r})
                (
                    out
                    / f"{name}_{label.replace(' ', '_').replace('+', 'plus').replace('(', '').replace(')', '')}.json"
                ).write_text(
                    json.dumps(
                        [{"ref": x, "hyp": h} for x, h in zip(refs, hyps, strict=True)], indent=1
                    )
                )
                print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / f"test_{'_'.join(a.names)}.csv", index=False)


if __name__ == "__main__":
    main()
