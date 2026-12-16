"""Try, on published files, the rule that finds interruptions of a recording.

``recording_from_nwb`` warns when a window covers a silence of all the units of
the file that is too long for its rate. This script measures that rule.

Consumes: ``references/recordings/data/`` (``fetch_recordings.py``) and, when it
is there, the NWB file of ``references/published/fetch_published.py``.
Produces: nothing but its output.

In dandisets 000140, 000129 and 000130 the column ``obs_intervals`` says when the
units were observed: the holes between its intervals are known, and the rule, which does not
read that column, is compared with them. Elsewhere nothing tells a hole from a
rest, and the silences found are only counted.

The two constants of the rule were set after 000140, 000006 and 000207 were read:
on these it is a description. 000129 and 000130 were chosen and downloaded
afterwards, and the constants were not changed: on these it is a validation.

Run from the root of the repository:

    python references/recordings/check_silences.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

from neurovisnn.io.nwb_adapter import _MIN_UNITS_FOR_SILENCES, _silences

DATA = Path(__file__).resolve().parent / "data"
PUBLISHED = Path.home() / ".cache" / "neurovisnn" / "published"
TOLERANCE_S = 1e-3


def known_holes(intervals: np.ndarray) -> np.ndarray:
    """Holes between the intervals, which all the units of a file share here."""
    spans = np.unique(intervals, axis=0)
    holes = np.column_stack([spans[:-1, 1], spans[1:, 0]])
    return holes[holes[:, 1] - holes[:, 0] > TOLERANCE_S]


def main() -> int:
    dense = with_silence = 0
    files = [*sorted(DATA.glob("000*/*.nwb")), *sorted(PUBLISHED.glob("*.nwb"))]
    for path in files:
        with h5py.File(path, "r") as handle:
            units = handle["units"]
            times = units["spike_times"][:]
            n_units = len(units["spike_times_index"])
            observed = units["obs_intervals"][:] if "obs_intervals" in units else None
        found = _silences(times, n_units)[2:]  # the first two are the ends of the file
        longest = (found[:, 1] - found[:, 0]).max() if len(found) else 0.0
        if observed is not None:
            holes = known_holes(observed)
            inside = (found[:, None, 0] <= holes[None, :, 0] + TOLERANCE_S) & (
                found[:, None, 1] >= holes[None, :, 1] - TOLERANCE_S
            )
            missed = holes[~inside.any(axis=0)]
            lengths = 1000 * (missed[:, 1] - missed[:, 0])
            rests = found[~inside.any(axis=1)]
            rests_ms = 1000 * (rests[:, 1] - rests[:, 0])
            print(
                f"{path.name}: {len(holes)} known holes, {int(inside.any(axis=0).sum())} found, "
                f"{len(rests)} silence(s) that are no hole; "
                f"missed ones last {np.round(np.unique(lengths.round()), 0).tolist()} ms, "
                f"those that are no hole {np.sort(rests_ms.round()).tolist()} ms"
            )
        elif n_units >= _MIN_UNITS_FOR_SILENCES:
            dense += 1
            with_silence += bool(len(found))
            print(f"{path.name}: {n_units} units, {len(found)} silence(s), longest {longest:.2f} s")
    print(
        f"{len(files)} files; without obs_intervals, {dense} have at least "
        f"{_MIN_UNITS_FOR_SILENCES} units, {with_silence} of them with a silence"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
