"""Download and verify the Willett et al. (2021) handwriting dataset (CC0) from Zenodo.

    python scripts/download_data.py            # ~1.4 GB, resumable
    python scripts/download_data.py --extract  # also unpack into data/

Dataset DOI: 10.5061/dryad.wh70rxwmv (Dryad); mirror: https://zenodo.org/records/4695519
No account is needed. The data is never committed (data/ is git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/4695519/files/handwritingBCIData.tar.gz?download=1"
MD5 = "38b804d8bd271bd5981c7fda7f925eb8"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--extract", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    tgz = a.out / "handwritingBCIData.tar.gz"
    have = tgz.stat().st_size if tgz.exists() else 0
    if not (have and md5(tgz) == MD5):
        req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req) as r, tgz.open("ab" if have else "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    got = md5(tgz)
    if got != MD5:
        raise SystemExit(f"checksum mismatch: {got} != {MD5}; delete {tgz} and retry")
    print("checksum OK")
    if a.extract:
        with tarfile.open(tgz) as t:
            t.extractall(a.out, filter="data")
        print("extracted to", a.out / "handwritingBCIData")


if __name__ == "__main__":
    main()
