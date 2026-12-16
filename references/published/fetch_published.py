"""Download the two published recordings used to try the Neo and NWB adapters, and check them.

Usage, from the repository root:  python references/published/fetch_published.py [--data DIR]

Standard library only. Files go to DIR, by default ~/.cache/neurovisnn/published,
outside the repository. A file whose sum is wrong is not kept.

1. ``sub-11_ses-11_ecephys.nwb``, DANDI set 000207, version 0.230530.1822, CC BY 4.0.
   Cite the data, doi:10.48324/dandi.000207/0.230530.1822, and Zheng et al. (2022),
   doi:10.1038/s41593-022-01020-w. SHA-256 published by the DANDI archive.
2. ``dataset-1.nix``, from the repository NeuralEnsemble/elephant-data on G-Node GIN.
   CC BY-SA 4.0, as its LICENSE.md says for the folder of the data. Cite
   Riehle et al. (1997), doi:10.1126/science.278.5345.1950, the source that the
   documentation of Elephant gives.
   MD5 published in ``elephant/datasets.py`` of the Elephant package.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA = Path.home() / ".cache" / "neurovisnn" / "published"
TIMEOUT_S = 120


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    algorithm: str
    digest: str


NWB = Source(
    "sub-11_ses-11_ecephys.nwb",
    "https://api.dandiarchive.org/api/assets/844a9234-3b66-4fd7-b05d-81a54b12a001/download/",
    "sha256",
    "5485dbc8f8aca266ac312ea9ebe4cd7f915decfdef17f24ed436edacaa372037",
)
NIX = Source(
    "dataset-1.nix",
    # A tagged version, not the branch: GIN does not serve this file by commit.
    "https://gin.g-node.org/NeuralEnsemble/elephant-data/raw/v1.1.1/"
    "tutorials/tutorial_unitary_event_analysis/data/dataset-1.nix",
    "md5",
    "6449d2f4b8ae5beb1439d2b5dd03b078",
)
SOURCES = (NWB, NIX)


def matches(path: Path, source: Source) -> bool:
    """Integrity check against the published sum, not a security measure."""
    return hashlib.new(source.algorithm, path.read_bytes()).hexdigest() == source.digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="where the files go")
    target = parser.parse_args(argv).data
    target.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        path = target / source.name
        if not path.is_file():
            print(f"{source.name}: downloading")
            part = path.with_name(path.name + ".part")
            with urllib.request.urlopen(source.url, timeout=TIMEOUT_S) as response:
                part.write_bytes(response.read())
            if not matches(part, source):
                part.unlink()
                print(f"{source.name}: wrong {source.algorithm}, not kept", file=sys.stderr)
                return 1
            part.replace(path)
        elif not matches(path, source):
            print(f"{path}: wrong {source.algorithm}, delete it and try again", file=sys.stderr)
            return 1
        print(f"{source.name}: {path.stat().st_size} bytes, {source.algorithm} ok")
    print(f"done: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
