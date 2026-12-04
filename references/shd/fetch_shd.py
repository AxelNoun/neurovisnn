"""Download the Spiking Heidelberg Digits files and check them.

Usage, from the repository root:  python references/shd/fetch_shd.py

Standard library only. Files go to references/shd/data/, which git ignores.
The data are distributed under CC BY 4.0; cite Cramer et al. (2022),
doi:10.1109/TNNLS.2020.3044364.

Written from the description at
https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/ (file names and
the md5sums.txt file). Run once on 4 December 2026: both files downloaded and
their MD5 sums matched.
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://zenkelab.org/datasets"
FILES = ("shd_train.h5.gz", "shd_test.h5.gz")
TARGET = Path(__file__).resolve().parent / "data"


def md5_of(path: Path) -> str:
    digest = hashlib.md5()  # integrity check against the published sums, not security
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def published_sums() -> dict[str, str]:
    """Parse md5sums.txt: one '<hash> <file name>' pair per line."""
    with urllib.request.urlopen(f"{BASE_URL}/md5sums.txt", timeout=60) as response:
        text = response.read().decode("utf-8")
    sums = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            sums[parts[-1].lstrip("*")] = parts[0].lower()
    return sums


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    sums = published_sums()
    for name in FILES:
        archive = TARGET / name
        unpacked = TARGET / name.removesuffix(".gz")
        if unpacked.is_file():
            print(f"{unpacked.name}: already there")
            continue
        if not archive.is_file():
            print(f"{name}: downloading")
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", archive)
        expected = sums.get(name)
        if expected is None:
            print(f"{name}: no published MD5 sum found, stopping", file=sys.stderr)
            return 1
        if md5_of(archive) != expected:
            print(f"{name}: MD5 mismatch, delete {archive} and try again", file=sys.stderr)
            return 1
        print(f"{name}: MD5 ok, unpacking")
        with gzip.open(archive, "rb") as source, open(unpacked, "wb") as sink:
            shutil.copyfileobj(source, sink)
        archive.unlink()
    print(f"done: {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
