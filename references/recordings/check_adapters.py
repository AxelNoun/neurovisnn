"""Try the Neo and NWB adapters on published recordings, against a second reading.

Consumes: ``references/recordings/data/`` (``fetch_recordings.py``).
Produces: ``references/recordings/results/check.json`` (committed).

Second reading. The same cells are computed without the adapters: the NWB files
are read with PyNWB, the Blackrock file by the few lines of :func:`read_nev`.
Times are whole numbers there (microseconds, or samples at 30 kHz), so that the
step of a spike does not depend on the rounding of a division.

Windows, fixed before any result was read: 250 ms before to 450 ms after the
onset of the movement for MC_Maze, the window of the test trials of that file;
the two seconds that follow the start of the trial for the grasping task (event
TS-ON) and for dandiset 000006, whose comparison was added after the others.
All trials are taken, errors included, except those of the grasping task whose
window runs past the end of the recording.

Not part of the installed package. Needs ``pip install -e ".[nir,formats]"``.
Run from the root of the repository:

    python references/recordings/check_adapters.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import h5py
import neo
import numpy as np
import pynwb
import quantities as pq
from neo.utils import cut_segment_by_epoch

from neurovisnn.io.neo_adapter import recording_from_neo
from neurovisnn.io.nir_adapter import EventCount, EventsNotOnGrid
from neurovisnn.io.nwb_adapter import recording_from_nwb

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DT_MS = 1.0
MAZE_WINDOW_MS = (-250, 450)
GRASP_MS = 2000
TRIAL_START = 65296  # code of TS-ON in the files of Brochier et al. (2018)
NEV_RATE_HZ = 30000


def grid(spikes: list[np.ndarray], starts: np.ndarray, per_step: int, n_steps: int) -> np.ndarray:
    """(trial, step, unit) cells from whole-number times; no function of the package."""
    out = np.zeros((len(starts), n_steps, len(spikes)), dtype=np.uint8)
    for unit, times in enumerate(spikes):
        for trial, start in enumerate(starts):
            inside = times[(times >= start) & (times < start + n_steps * per_step)]
            out[trial, (inside - start) // per_step, unit] = 1
    return out


def microseconds(seconds) -> np.ndarray:
    return np.rint(np.asarray(seconds, dtype=float) * 1e6).astype(np.int64)


def compare(found: dict[str, np.ndarray], expected: dict[str, np.ndarray], counts: dict) -> dict:
    if {k: v.shape for k, v in found.items()} != {k: v.shape for k, v in expected.items()}:
        raise ValueError("the two readings do not have the same populations, trials or units")
    return {
        "shapes": {name: list(cells.shape) for name, cells in found.items()},
        "cells": sum(cells.size for cells in found.values()),
        "cells_with_a_spike": int(sum(int(cells.sum()) for cells in expected.values())),
        "cells_that_differ": int(sum((found[k] != expected[k]).sum() for k in found)),
        "spikes_merged": sum(count.n_merged for count in counts.values()),
    }


def check_maze(path: Path) -> dict:
    counts: dict[str, EventCount] = {}
    recording = recording_from_nwb(
        path,
        population="electrodes.group_name",
        align="move_onset_time",
        window_ms=MAZE_WINDOW_MS,
        dt_ms=DT_MS,
        counts=counts,
    )
    with pynwb.NWBHDF5IO(str(path), "r") as handle:
        nwb = handle.read()
        onset = microseconds(nwb.trials["move_onset_time"][:])
        units: dict[str, list[np.ndarray]] = {}
        for unit in range(len(nwb.units)):
            (area,) = set(nwb.units["electrodes"][unit]["group_name"])
            units.setdefault(area, []).append(microseconds(nwb.units["spike_times"][unit]))
    starts = onset + MAZE_WINDOW_MS[0] * 1000
    n_steps = MAZE_WINDOW_MS[1] - MAZE_WINDOW_MS[0]
    expected = {area: grid(spikes, starts, 1000, n_steps) for area, spikes in units.items()}
    return compare(recording.spikes, expected, counts)


def check_relative_clock(paths: list[Path]) -> dict:
    """Dandiset 000006: the events of a trial are not on the clock of its start.

    The cells are compared on a window that begins at the start of the trial,
    which is on the clock of the spikes as far as their range tells. This checks
    the reading of the file, not what happens in the trial at that moment.
    """
    refused, gaps, events, first_spikes, last_spikes = 0, [], [], [], []
    units = cells = with_spike = differ = merged = 0
    for path in paths:
        try:
            recording_from_nwb(
                path, population="cell_type", align="cue_start_time", window_ms=(0, 500), dt_ms=1.0
            )
        except ValueError as error:
            refused += "outside its own trial" in str(error)
        counts: dict[str, EventCount] = {}
        recording = recording_from_nwb(
            path, population="cell_type", window_ms=(0, GRASP_MS), dt_ms=DT_MS, counts=counts
        )
        with pynwb.NWBHDF5IO(str(path), "r") as handle:
            nwb = handle.read()
            starts = microseconds(nwb.trials["start_time"][:])
            types: dict[str, list[np.ndarray]] = {}
            for unit in range(len(nwb.units)):
                times = microseconds(nwb.units["spike_times"][unit])
                types.setdefault(nwb.units["cell_type"][unit], []).append(times)
        expected = {name: grid(spikes, starts, 1000, GRASP_MS) for name, spikes in types.items()}
        found = compare(recording.spikes, expected, counts)
        units += sum(len(spikes) for spikes in types.values())
        cells += found["cells"]
        with_spike += found["cells_with_a_spike"]
        differ += found["cells_that_differ"]
        merged += found["spikes_merged"]
        with h5py.File(path, "r") as handle:
            start = handle["intervals/trials/start_time"][:]
            gaps.append(float(np.median(np.diff(start))))
            events.append(float(np.nanmedian(handle["intervals/trials/cue_start_time"][:])))
            spike_times = handle["units/spike_times"][:]
            first_spikes.append(float(spike_times.min() - start[0]))
            last_spikes.append(float(spike_times.max() - start[-1]))
    return {
        "sessions": len(paths),
        "refused": refused,
        "median_time_between_trial_starts_s": [min(gaps), max(gaps)],
        "median_cue_start_time_s": [min(events), max(events)],
        "first_spike_after_the_first_trial_start_s": [min(first_spikes), max(first_spikes)],
        "last_spike_after_the_last_trial_start_s": [min(last_spikes), max(last_spikes)],
        "units": units,
        "cells": cells,
        "cells_with_a_spike": with_spike,
        "cells_that_differ": differ,
        "spikes_merged": merged,
    }


def read_nev(path: Path) -> tuple[dict[tuple[int, int], np.ndarray], np.ndarray]:
    """Samples of the spikes of each (electrode, unit), and of the trial starts."""
    raw = path.read_bytes()
    header, packet, rate = (int(v) for v in np.frombuffer(raw, "<u4", 3, offset=12))
    if raw[:8] != b"NEURALEV" or rate != NEV_RATE_HZ or (len(raw) - header) % packet:
        raise ValueError(f"{path.name} is not the file this function was written for")
    fields = {
        "names": ["sample", "id", "unit", "code"],
        "formats": ["<u4", "<u2", "u1", "<u2"],
        "offsets": [0, 4, 6, 8],
        "itemsize": packet,
    }
    data = np.frombuffer(raw, np.dtype(fields), offset=header)
    samples = data["sample"].astype(np.int64)
    spikes = {
        (int(e), int(u)): samples[(data["id"] == e) & (data["unit"] == u)]
        for e, u in np.unique(data[["id", "unit"]][data["id"] > 0])
    }
    return spikes, samples[(data["id"] == 0) & (data["code"] == TRIAL_START)]


def check_grasp(path: Path) -> dict:
    """One long segment read by Neo, cut into trials by Neo, then read by the adapter."""
    segment = neo.io.BlackrockIO(filename=str(path.with_suffix(""))).read_block().segments[0]
    (events,) = [e for e in segment.events if e.name == "digital_input_port"]
    onsets = events.times[np.asarray(events.labels).astype(str) == str(TRIAL_START)]
    sorted_units = [t for t in segment.spiketrains if t.annotations["unit_id"] > 0]
    short = neo.Segment()
    short.spiketrains.extend(sorted_units)
    # The adapter refuses a trial cut short by the end of the recording: leave it out, counted.
    whole = np.asarray(onsets + GRASP_MS * pq.ms <= segment.t_stop, dtype=bool)
    onsets = onsets[whole]
    n = len(onsets)
    epoch = neo.Epoch(
        times=onsets, durations=np.full(n, GRASP_MS) * pq.ms, labels=np.array(["trial"] * n)
    )
    block = neo.Block()
    block.segments.extend(cut_segment_by_epoch(short, epoch, reset_time=True))
    counts: dict[str, EventCount] = {}
    recording = recording_from_neo(
        block, dt_ms=DT_MS, population=lambda train: "motor cortex", counts=counts
    )
    spikes, starts = read_nev(path)
    units = [
        spikes[int(t.annotations["channel_id"]), int(t.annotations["unit_id"])]
        for t in sorted_units
    ]
    if len(units) != sum(unit > 0 for _, unit in spikes):
        raise ValueError("Neo and the second reading do not find the same sorted units")
    expected = {"motor cortex": grid(units, starts[whole], NEV_RATE_HZ // 1000, GRASP_MS)}
    found = compare(recording.spikes, expected, counts)
    return {**found, "trials_cut_short_by_the_end": int((~whole).sum())}


def main() -> int:
    warnings.simplefilter("ignore", EventsNotOnGrid)  # the counts are in the results
    maze = {("train" if "train" in p.name else "test"): p for p in (DATA / "000140").glob("*.nwb")}
    results = {
        "script": "references/recordings/check_adapters.py",
        "versions": {m.__name__: m.__version__ for m in (neo, pynwb, h5py, np)},
        "dt_ms": DT_MS,
        "nwb_000140": {name: check_maze(maze[name]) for name in ("train", "test")},
        "nwb_000006": check_relative_clock(sorted((DATA / "000006").glob("*.nwb"))),
        "neo_i140703": check_grasp(DATA / "gin" / "i140703-001-03.nev"),
    }
    out = HERE / "results" / "check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes((json.dumps(results, indent=1) + "\n").encode("utf-8"))
    print(json.dumps(results, indent=1))
    compared = [*results["nwb_000140"].values(), results["nwb_000006"], results["neo_i140703"]]
    relative = results["nwb_000006"]
    same = all(found["cells_that_differ"] == 0 for found in compared)
    return 0 if same and relative["refused"] == relative["sessions"] == 53 else 1


if __name__ == "__main__":
    sys.exit(main())
