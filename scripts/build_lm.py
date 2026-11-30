"""Build the character n-gram LM from WikiText-103 (raw) text.

    python scripts/build_lm.py --max-chars 60000000 --order 6

Downloads nothing: put wikitext-103-raw-v1.zip in data/ first
(https://wikitext.smerity.com/wikitext-103-raw-v1.zip, CC BY-SA 3.0). The LM file goes to
data/ and is never committed.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from hwbci.lm import CharNGram, clean_text

ap = argparse.ArgumentParser()
ap.add_argument("--zip", type=Path, default=Path("data/wikitext-103-raw-v1.zip"))
ap.add_argument("--out", type=Path, default=Path("data/lm_char.npz"))
ap.add_argument("--order", type=int, default=6)
ap.add_argument("--discount", type=float, default=0.75)
ap.add_argument("--max-chars", type=int, default=60_000_000)
a = ap.parse_args()


def sentences():
    total = 0
    with zipfile.ZipFile(a.zip) as z, z.open("wikitext-103-raw/wiki.train.raw") as f:
        for raw in f:
            line = raw.decode("utf8", "ignore")
            if line.lstrip().startswith("="):  # section headings
                continue
            for s in clean_text(line):
                yield s
                total += len(s)
            if total >= a.max_chars:
                break
    print(f"used {total:,} characters")


lm = CharNGram(a.order, a.discount).fit(sentences())
lm.save(a.out)
print("saved", a.out, [len(k) for k in lm.keys], "k-grams per order")
