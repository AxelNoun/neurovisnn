"""Compare the argument ``observed`` with the column ``obs_intervals``, on published files.

Consumes: the files of ``references/recordings/data/`` (``fetch_recordings.py``)
that hold ``obs_intervals``: dandisets 000129, 000130 and 000140.
Produces: nothing but its output. The column is removed from temporary copies;
the data are not changed.

Each trial is read twice: from the file, and from the copy with the same
intervals given as ``observed``. Both must give the same cells, or both refuse.

Run from the root of the repository:

    python references/recordings/check_observed.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import h5py
import numpy as np

from neurovisnn.io.nwb_adapter import recording_from_nwb

DATA = Path(__file__).resolve().parent / "data"
DANDISETS = ("000129", "000130", "000140")
#: The first window falls between interruptions, the second one meets many of them.
WINDOWS_MS = ((0, 600), (-300, 1500))
MAX_TRIALS = 100


def read(path: Path, trial: int, window_ms: tuple[int, int], observed=None):
    """The cells of one trial, or None when the units were not observed all along."""
    try:
        recording = recording_from_nwb(
            path,
            population="heldout",
            window_ms=window_ms,
            dt_ms=1.0,
            trials=[trial],
            observed=observed,
        )
    except ValueError as error:
        if "not observed" not in str(error):
            raise
        return None
    return recording.spikes


def same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def main() -> int:
    warnings.simplefilter("ignore")  # lost spikes are the subject of check_adapters.py
    files = [p for number in DANDISETS for p in sorted((DATA / number).glob("*.nwb"))]
    if not files:
        print("no file: run fetch_recordings.py")
        return 1
    wrong = 0
    with tempfile.TemporaryDirectory() as folder:
        for path in files:
            copy = Path(shutil.copy(path, folder))
            with h5py.File(copy, "r+") as handle:
                units = handle["units"]
                # All the units of these files share the same intervals.
                observed = np.unique(units["obs_intervals"][:], axis=0)
                del units["obs_intervals"], units["obs_intervals_index"]
                n_trials = len(handle["intervals/trials/start_time"])
            trials = np.unique(np.linspace(0, n_trials - 1, MAX_TRIALS).astype(int))
            for window in WINDOWS_MS:
                pairs = [
                    (read(path, t, window), read(copy, t, window, observed))
                    for t in trials.tolist()
                ]
                differ = sum(not same(a, b) for a, b in pairs)
                refused = sum(a is None for a, _ in pairs)
                wrong += differ
                print(
                    f"{path.name} {window} ms: {len(pairs)} trials, {refused} refused, "
                    f"{differ} that differ"
                )
            copy.unlink()
    return int(wrong > 0)


if __name__ == "__main__":
    sys.exit(main())
