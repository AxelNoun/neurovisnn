"""Download the published recordings on which the Neo and NWB adapters are tried.

Produces: ``references/recordings/data/`` (not committed), 404 MB in 60 files.
Each file is compared with a SHA-256: the one DANDI publishes for the NWB
files, and for the Blackrock file the one of the copy used on 16 December 2026.
Its repository publishes an MD5 and a size instead, in the git-annex key of the
file (MD5-s168323228--2c19fedac036b789e3a1192541a6f338); that copy has both.

Only the standard library. Run from the root of the repository:

    python references/recordings/fetch_recordings.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DANDI = "https://api.dandiarchive.org/api"
DANDISETS = {
    "000140": "0.220113.0408",
    "000006": "0.220126.1855",
    "000129": "0.241017.1444",
    "000130": "0.241017.1448",
}
NEV = "i140703-001-03.nev"
NEV_URL = f"https://gin.g-node.org/INT/multielectrode_grasp/raw/master/datasets_blackrock/{NEV}"
NEV_SHA256 = "624ff677ea548b9840436d58ed1815a119db793630ff01d76378a25a1504efe0"


def wanted() -> list[tuple[Path, str, str]]:
    """Destination, address and SHA-256 of every file."""
    files = [(DATA / "gin" / NEV, NEV_URL, NEV_SHA256)]
    for number, version in DANDISETS.items():
        listing = f"{DANDI}/dandisets/{number}/versions/{version}/assets/"
        with urllib.request.urlopen(f"{listing}?page_size=200&metadata=true", timeout=120) as page:
            found = json.load(page)
        if found["next"]:
            raise RuntimeError(f"dandiset {number}: the listing has more than one page")
        files += [
            (
                DATA / number / Path(asset["path"]).name,
                f"{DANDI}/assets/{asset['asset_id']}/download/",
                asset["metadata"]["digest"]["dandi:sha2-256"],
            )
            for asset in found["results"]
        ]
    return files


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    wrong = 0
    files = wanted()
    for path, url, expected in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            part = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as source, part.open("wb") as target:
                while block := source.read(1 << 20):
                    target.write(block)
            part.replace(path)
        if sha256(path) != expected:
            wrong += 1
            print(f"{path.name}: the SHA-256 is not the expected one")
    print(f"{len(files)} files, {wrong} with a wrong SHA-256")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
