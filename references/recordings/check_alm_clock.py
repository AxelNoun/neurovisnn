"""What the spike times of dandiset 000006 are relative to, from the original data.

Consumes: the ``.mat`` files of ``Ephys.zip`` (doi:10.25378/janelia.7007846,
CC BY-NC 4.0, 237 MB, not committed, MD5 a80a04da230614b7e02509e27296cf31) and
the NWB files fetched by ``fetch_recordings.py``.
Produces: ``references/recordings/results/alm_clock.json`` (committed).

Working hypothesis, read in the MATLAB code of the same archive: a spike time is
relative to the go cue, except in the first ten and the last ten trials of each
unit, which that code leaves out of its alignment. An aligned trial runs from
3.47 s before the cue to 2.93 s after it. A trial that is not runs from -0.77 to
5.63 s. The two limits below tell them apart.
Exploratory: the limits were set after looking at 31 sessions.

The delay of those trials is then measured on the activity alone: the shift that
makes the firing rates of the units most like their rates in the aligned trials.
Neither the recording window nor the MATLAB code enters that measure, except for
the choice of the two groups of trials.

Needs SciPy, which the package does not use. Run from the root of the repository:

    python references/recordings/check_alm_clock.py PATH/TO/ProcessedData
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
NWB = HERE / "data" / "000006"
EDGE_TRIALS = 10
ONLY_ALIGNED_BEFORE_S = -0.79
ONLY_UNALIGNED_AFTER_S = 2.95
STEP_S = 0.05
ALIGNED_WINDOW_S = (-3.4, 2.9)
EDGE_WINDOW_S = (-0.7, 5.6)
LONGEST_DELAY_S = 4.0
SHORTEST_OVERLAP_S = 1.5
MIN_UNITS = 10
MIN_EDGE_TRIALS = 6
MIN_ALIGNED_TRIALS = 20


def aligned_trials(trials: np.ndarray, last_hit: int) -> np.ndarray:
    """The range of trials that the MATLAB code aligns, for one unit."""
    first = max(trials.min(), 1) + EDGE_TRIALS
    last = min(trials.max(), last_hit) - EDGE_TRIALS
    return (trials >= first) & (trials <= last)


def rates(series: list, chosen: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Mean rate of each unit at each step of a window, over the chosen trials."""
    steps = round((window[1] - window[0]) / STEP_S)
    edges = window[0] + STEP_S * np.arange(steps + 1)
    counts = [np.histogram(t[np.isin(k, chosen)], edges)[0] for t, k in series]
    return np.array(counts) / (len(chosen) * STEP_S)


def edge_delay(series: list, types: np.ndarray, last_hit: int) -> tuple[float, float, float] | None:
    """Delay of the edge trials, its correlation, and the one without a delay.

    None when the session has too few units or trials. Only the trials with an
    answer (first four rows of ``types``) and no early lick (row 6) are used, and
    the units that were recorded from the start to the end of the session.
    """
    series = [(t, k) for t, k in series if len(t)]
    if len(series) < MIN_UNITS:
        return None
    first = np.array([max(k.min(), 1) for _, k in series])
    last = np.array([min(k.max(), last_hit) for _, k in series])
    whole = (first <= 3) & (last >= np.median(last) - 3)
    if whole.sum() < MIN_UNITS:
        return None
    series = [one for one, kept in zip(series, whole, strict=True) if kept]
    first, last = first[whole], last[whole]
    answered = np.flatnonzero(types[:4].any(axis=0) & (types[6] == 0)) + 1
    middle = (answered >= first.max() + EDGE_TRIALS) & (answered <= last.min() - EDGE_TRIALS)
    edge = (answered < first.min() + EDGE_TRIALS) | (
        (answered > last.max() - EDGE_TRIALS) & (answered <= last.min())
    )
    if edge.sum() < MIN_EDGE_TRIALS or middle.sum() < MIN_ALIGNED_TRIALS:
        return None
    reference = rates(series, answered[middle], ALIGNED_WINDOW_S)
    shifted = rates(series, answered[edge], EDGE_WINDOW_S)
    offset = round((EDGE_WINDOW_S[0] - ALIGNED_WINDOW_S[0]) / STEP_S)
    found = []
    for delay in range(round(LONGEST_DELAY_S / STEP_S) + 1):
        place = np.arange(shifted.shape[1]) + offset - delay
        common = (place >= 0) & (place < reference.shape[1])
        if common.sum() * STEP_S < SHORTEST_OVERLAP_S:
            continue
        a, b = reference[:, place[common]], shifted[:, common]
        a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
        found.append((float((a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum())), delay))
    best, delay = max(found)
    return delay * STEP_S, best, found[0][0]


def nwb_units(name: str) -> dict[int, np.ndarray]:
    """Spike times of each unit of the NWB file of a session; empty without a file."""
    animal, day = name.removesuffix(".mat").split("_")[-2:]
    path = NWB / f"sub-{animal.lower()}_ses-{day.replace('-', '')}.nwb"
    if not path.is_file():
        return {}
    with h5py.File(path, "r") as handle:
        ends = handle["units/spike_times_index"][:].astype(np.int64)
        times = np.split(handle["units/spike_times"][:], ends[:-1])
        return dict(zip(handle["units/id"][:].tolist(), times, strict=True))


def main(folder: Path) -> int:
    files = sorted(folder.glob("*_psth.mat"))
    if not files:
        raise FileNotFoundError(f"no *_psth.mat file in {folder}")
    keys = ("spikes", "before", "after")
    inside, outside = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
    sessions = units = in_nwb = same = never_aligned = 0
    delays = []
    for path in files:
        content = loadmat(path, struct_as_record=False, squeeze_me=True)
        pairs = zip(np.atleast_1d(content["meta"]), np.atleast_1d(content["obj"]), strict=True)
        for meta, session in pairs:
            sessions += 1
            published = nwb_units(meta.filename)
            origin = np.asarray(session.trialStartTimes, float)  # seconds
            origin = origin + np.asarray(session.trialPropertiesHash.value[2], float)  # cue
            hits = np.asarray(session.trialTypeMat)[:2].any(axis=0)
            last_hit = int(np.flatnonzero(hits)[-1]) + 1
            numbers = np.atleast_1d(meta.unitNum)
            series = np.atleast_1d(session.eventSeriesHash.value)
            spikes = [
                (
                    np.atleast_1d(unit.eventTimes).astype(float),
                    np.atleast_1d(unit.eventTrials).astype(int),
                )
                for unit in series
            ]
            delay = edge_delay(spikes, np.asarray(session.trialTypeMat), last_hit)
            if delay is not None:
                delays.append(delay)
            for number, (times, trials) in zip(numbers, spikes, strict=True):
                if not len(times):
                    continue
                units += 1
                aligned = aligned_trials(trials, last_hit)
                never_aligned += not aligned.any()
                for part, chosen in ((inside, aligned), (outside, ~aligned)):
                    part["spikes"] += int(chosen.sum())
                    part["before"] += int((times[chosen] < ONLY_ALIGNED_BEFORE_S).sum())
                    part["after"] += int((times[chosen] > ONLY_UNALIGNED_AFTER_S).sum())
                if int(number) in published:
                    in_nwb += 1
                    found, expected = published[int(number)], origin[trials - 1] + times
                    same += len(found) == len(expected) and np.allclose(
                        np.sort(found), np.sort(expected), rtol=0, atol=1e-6
                    )
    shift, best, unshifted = np.array(delays).T
    results = {
        "script": "references/recordings/check_alm_clock.py",
        "sessions": sessions,
        "units": units,
        "units_in_the_nwb_files": in_nwb,
        "of_which_equal_to_start_plus_cue_plus_time": int(same),
        "limits_s": [ONLY_ALIGNED_BEFORE_S, ONLY_UNALIGNED_AFTER_S],
        "aligned_trials": inside,
        "ten_first_and_ten_last_trials": outside,
        "units_without_an_aligned_spike": never_aligned,
        "delay_of_those_trials_from_the_activity": {
            "sessions": len(delays),
            "delay_s_min_median_max": np.percentile(shift, [0, 50, 100]).round(2).tolist(),
            "median_correlation": round(float(np.median(best)), 2),
            "median_correlation_without_delay": round(float(np.median(unshifted)), 2),
        },
    }
    out = HERE / "results" / "alm_clock.json"
    out.write_bytes((json.dumps(results, indent=1) + "\n").encode("utf-8"))
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
