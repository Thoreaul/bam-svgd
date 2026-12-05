"""Download the Covertype dataset (LIBSVM 'covtype.binary', scaled to [0, 1]) for Experiment 3.

Source: LIBSVM Data, https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html
Original data: UCI Covertype (Blackard & Dean, 1999); binary version as in
Collobert, Bengio & Bengio (2002). 581,012 samples, 54 features.

Usage:
    python scripts/download_data.py [--dest data/]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/covtype.libsvm.binary.scale.bz2"
)
FILENAME = "covtype.libsvm.binary.scale.bz2"
SHA256 = "68d6c54c1f7f5380b2f9eb652471522fef8a5ac255c4a0e3b2096428241ad799"  # file used for the reported results


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dest", default=str(Path(__file__).resolve().parents[1] / "data"))
    args = parser.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / FILENAME
    if target.exists():
        print(f"{target} already exists.")
    else:
        print(f"Downloading {URL}")
        tmp = target.with_suffix(".part")
        with urllib.request.urlopen(URL) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f)
        tmp.rename(target)
        print(f"Saved to {target} ({target.stat().st_size / 1e6:.1f} MB)")

    if SHA256 is not None:
        digest = sha256(target)
        if digest != SHA256:
            print(f"SHA-256 mismatch: expected {SHA256}, got {digest}", file=sys.stderr)
            return 1
        print("SHA-256 verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
