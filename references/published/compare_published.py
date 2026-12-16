"""Compare the Neo and NWB adapters with an independent reading of two published files.

Usage, from the repository root:  python references/published/compare_published.py [--data DIR]

Reads the two files of fetch_published.py, changes nothing, prints one line per
reading. Returns 1 when a unit, a trial, a spike count or a cell differs.

The second reading uses PyNWB and Neo directly. It shares no code with the
adapters: times are turned into whole nanoseconds and divided with integers, so
the step of a spike does not depend on the rounding of seconds. Assumption,
checked for each file: the stored times are whole numbers of nanoseconds.

Choices made from the metadata of the files, not from the results:

- NWB populations: the brain region of the electrode of each unit (column
  ``location``); all 14 units, all trials.
- NWB windows: those of the analysis code of the authors
  (github.com/rutishauserlab/cogboundary-zheng). First boundary of each clip, start
  of the clip, start of the image in the two memory tests.
- Neo populations: the file holds neither names nor annotations. Its two trains
  per segment become ``neuron_1`` and ``neuron_2``, after their place.
- Neo window: the whole segment.
"""

from __future__ import annotations

import argparse
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fetch_published import DEFAULT_DATA, NIX, NWB, matches

from neurovisnn.io.neo_adapter import recording_from_neo
from neurovisnn.io.nir_adapter import EventsNotOnGrid
from neurovisnn.io.nwb_adapter import WindowMaybeUnobserved, recording_from_nwb, trials_column

DT_MS = 1
NS_PER_MS = 1_000_000
#: A stored time may differ from a whole nanosecond by the rounding of a float only.
NS_TOLERANCE = 1e-2
#: table of trials, event, window in ms, column that holds the condition
NWB_READINGS = (
    ("encoding_table", "boundary1_time", (-500, 1000), "stimCategory"),
    ("encoding_table", "start_time", (-500, 1000), "stimCategory"),
    ("recognition_table", "start_time", (-500, 3500), "boundary_type"),
    ("timediscrimination_table", "start_time", (-500, 5000), "boundary_type"),
)


@dataclass
class Expected:
    """The second reading: for each population, each trial and each unit, spikes per step."""

    cells: dict[str, list[list[Counter[int]]]]
    n_outside: int
    n_steps: int


def nanoseconds(times: np.ndarray, per_unit: int) -> list[int]:
    exact = np.asarray(times, dtype=float) * per_unit
    whole = np.rint(exact)
    if exact.size and np.abs(exact - whole).max() > NS_TOLERANCE:
        raise ValueError("the stored times are not whole numbers of nanoseconds")
    return [int(t) for t in whole]


def steps_of(times_ns: list[int], begin_ns: int, n_steps: int) -> Counter[int]:
    steps = ((t - begin_ns) // (DT_MS * NS_PER_MS) for t in times_ns)
    return Counter(s for s in steps if 0 <= s < n_steps)


def read_with_pynwb(path: Path, table: str, event: str, window: tuple[int, int]) -> Expected:
    import pynwb

    with pynwb.NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        regions = [str(r) for r in nwb.electrodes["location"][:]]
        rows = [int(r) for r in nwb.units["electrodes"].data[:]]
        units = [
            nanoseconds(nwb.units.get_unit_spike_times(u), 10**9) for u in range(len(nwb.units))
        ]
        events = nanoseconds(nwb.intervals[table][event][:], 10**9)
    n_steps = (window[1] - window[0]) // DT_MS
    cells: dict[str, list[list[Counter[int]]]] = {}
    for region in dict.fromkeys(regions[r] for r in rows):
        members = [times for times, r in zip(units, rows, strict=True) if regions[r] == region]
        cells[region] = [
            [steps_of(times, e + window[0] * NS_PER_MS, n_steps) for times in members]
            for e in events
        ]
    return Expected(cells, 0, n_steps)


def read_with_neo(block) -> Expected:
    n_trains = len(block.segments[0].spiketrains)
    cells: dict[str, list[list[Counter[int]]]] = {}
    n_steps = round(float(block.segments[0].t_stop.rescale("ms")) / DT_MS)
    n_all = 0
    for place in range(n_trains):
        rows = []
        for segment in block.segments:
            times = nanoseconds(segment.spiketrains[place].rescale("ms").magnitude, NS_PER_MS)
            n_all += len(times)
            rows.append([steps_of(times, 0, n_steps)])
        cells[f"neuron_{place + 1}"] = rows
    n_in = sum(sum(c.values()) for rows in cells.values() for row in rows for c in row)
    return Expected(cells, n_all - n_in, n_steps)


def compare(name: str, recording, counts, expected: Expected) -> int:
    """Print one line; return the number of differences."""
    wrong = int(list(recording.spikes) != list(expected.cells))
    totals: Counter[str] = Counter()
    for population, rows in expected.cells.items():
        grid = np.zeros((len(rows), expected.n_steps, len(rows[0])), dtype=np.uint8)
        merged = 0
        for k, row in enumerate(rows):
            for u, steps in enumerate(row):
                merged += sum(steps.values()) - len(steps)
                for step in steps:
                    grid[k, step, u] = 1
        read = recording.spikes.get(population)
        if read is None or read.shape != grid.shape:
            wrong += 1
            continue
        count = counts[population]
        totals["cells that differ"] += int((read != grid).sum())
        totals["units"] += grid.shape[2]
        totals["spikes"] += count.n_events
        totals["outside"] += count.n_outside_window
        totals["merged"] += count.n_merged
        wrong += int(count.n_merged != merged)
        wrong += int(count.n_spikes != int(grid.sum()))
    wrong += int(totals["outside"] != expected.n_outside)
    wrong += totals["cells that differ"]
    print(
        f"{name}: {recording.n_trials} trials, {recording.n_steps} steps of {DT_MS} ms, "
        f"units { ({p: g.shape[2] for p, g in recording.spikes.items()}) }, "
        f"{totals['spikes']} spikes, {totals['outside']} outside, {totals['merged']} merged, "
        f"{totals['cells that differ']} cells that differ, {wrong} difference(s) in all"
    )
    return wrong


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    data = parser.parse_args(argv).data
    for source in (NWB, NIX):
        if not (data / source.name).is_file() or not matches(data / source.name, source):
            parser.error(f"{data / source.name} is missing or changed: run fetch_published.py")
    # The counts of lost spikes are printed and compared below.
    warnings.simplefilter("ignore", EventsNotOnGrid)

    wrong = 0
    path = data / NWB.name
    for table, event, window, condition in NWB_READINGS:
        counts: dict = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", WindowMaybeUnobserved)
            recording = recording_from_nwb(
                path,
                population="electrodes.location",
                trials_table=table,
                align=event,
                window_ms=window,
                dt_ms=DT_MS,
                counts=counts,
            )
        for warning in caught:
            print(f"    {warning.category.__name__}: {warning.message}")
        expected = read_with_pynwb(path, table, event, window)
        wrong += compare(f"NWB {table}, {event} {window}", recording, counts, expected)
        conditions = Counter(int(c) for c in trials_column(path, condition, trials_table=table))
        print(f"    trials per {condition}: {dict(sorted(conditions.items()))}")

    from neo.io import NixIO

    with NixIO(str(data / NIX.name), "ro") as io:
        block = io.read_all_blocks()[0]
    expected = read_with_neo(block)
    for segment in block.segments:
        for place, train in enumerate(segment.spiketrains):
            train.annotate(population=f"neuron_{place + 1}")
    counts = {}
    recording = recording_from_neo(block, dt_ms=DT_MS, counts=counts)
    wrong += compare("Neo, whole segments", recording, counts, expected)
    print("no difference" if not wrong else f"{wrong} difference(s)")
    return int(wrong > 0)


if __name__ == "__main__":
    raise SystemExit(main())
