"""NWB files. They are written by PyNWB; the expected cells are written by hand."""

from __future__ import annotations

import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("h5py")
pynwb = pytest.importorskip("pynwb")

from neurovisnn.core.model import Design  # noqa: E402
from neurovisnn.io.nir_adapter import EventsNotOnGrid  # noqa: E402
from neurovisnn.io.nwb_adapter import (  # noqa: E402
    ObservationNotStated,
    WindowMaybeUnobserved,
    recording_from_nwb,
    trials_column,
)

# The made-up files hold few spikes, and most do not say when their units were observed.
# The last tests are about that.
pytestmark = [
    pytest.mark.filterwarnings("ignore::neurovisnn.io.nwb_adapter.WindowMaybeUnobserved"),
    pytest.mark.filterwarnings("ignore::neurovisnn.io.nwb_adapter.ObservationNotStated"),
]

# Seconds on the clock of the session. Trials start at 10, 20 and 30 s, the
# stimulus comes 0.1 s later, except in the third trial, which has none.
UNITS = [
    ("exc", [10.0005, 10.1052, 20.0999, 25.0]),
    ("inh", [10.1001, 20.1030]),
    ("exc", [20.1001, 30.0]),
]
WINDOW = (-5.0, 5.0)


def _file(path: Path, *, observed=None, populations=True) -> Path:
    nwb = pynwb.NWBFile("made-up session", "id", datetime(2026, 1, 1, tzinfo=UTC))
    if populations:
        nwb.add_unit_column("population", "population of the unit")
    nwb.add_trial_column("stimulus_time", "onset of the stimulus, s")
    nwb.add_trial_column("condition", "condition of the trial")
    for start, stimulus, condition in (
        (10.0, 10.1, "left"),
        (20.0, 20.1, "right"),
        (30.0, np.nan, "left"),
    ):
        nwb.add_trial(
            start_time=start, stop_time=start + 1, stimulus_time=stimulus, condition=condition
        )
    for population, times in UNITS:
        extra = {"population": population} if populations else {}
        if observed is not None:
            extra["obs_intervals"] = observed
        nwb.add_unit(spike_times=times, **extra)
    with pynwb.NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


def _cells(grid):
    return {tuple(int(v) for v in row) for row in np.argwhere(grid)}


def test_a_window_is_cut_around_the_event_of_each_trial(tmp_path: Path) -> None:
    path = _file(tmp_path / "a.nwb")
    counts = {}
    rec = recording_from_nwb(
        path,
        population="population",
        window_ms=WINDOW,
        dt_ms=1.0,
        align="stimulus_time",
        trials=[0, 1],
        counts=counts,
    )
    # What lies between two windows belongs to no trial: it is not a loss.
    assert (counts["exc"].n_events, counts["exc"].n_outside_window) == (2, 0)
    # Step 5 starts at the stimulus. 10.1052 is 0.2 ms after the window ends at 10.105.
    assert rec.spikes["exc"].shape == (2, 10, 2) and rec.spikes["inh"].shape == (2, 10, 1)
    assert _cells(rec.spikes["exc"]) == {(1, 4, 0), (1, 5, 1)}
    assert _cells(rec.spikes["inh"]) == {(0, 5, 0), (1, 8, 0)}
    conditions = trials_column(path, "condition", trials=[0, 1])
    assert conditions == ["left", "right"]
    Design(conditions=conditions).validate(rec)


def test_the_start_of_the_trial_is_the_default_event(tmp_path: Path) -> None:
    rec = recording_from_nwb(
        _file(tmp_path / "a.nwb"), population="population", window_ms=(0.0, 2.0), dt_ms=1.0
    )
    assert _cells(rec.spikes["exc"]) == {(0, 0, 0), (2, 0, 1)}


def test_chosen_units_keep_their_order(tmp_path: Path) -> None:
    path = _file(tmp_path / "a.nwb")
    rec = recording_from_nwb(
        path, population="population", window_ms=(0.0, 2.0), dt_ms=1.0, units=[2]
    )
    assert list(rec.spikes) == ["exc"] and _cells(rec.spikes["exc"]) == {(2, 0, 0)}
    for units in ([5], [0, 0], [-1]):
        with pytest.raises(ValueError, match="different rows between 0 and 2"):
            recording_from_nwb(
                path, population="population", window_ms=(0.0, 2.0), dt_ms=1.0, units=units
            )


def test_merged_spikes_are_reported(tmp_path: Path) -> None:
    # 10.0005 and 10.1052 share the only step, 200 ms long from the start of the trial.
    with pytest.warns(EventsNotOnGrid, match="0 are outside .* 1 share"):
        recording_from_nwb(
            _file(tmp_path / "a.nwb"),
            population="population",
            window_ms=(0.0, 200.0),
            dt_ms=200.0,
            units=[0],
        )


def test_a_trial_without_the_event_is_not_dropped_silently(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"1 trial\(s\) have no time in 'stimulus_time'"):
        recording_from_nwb(
            _file(tmp_path / "a.nwb"),
            population="population",
            window_ms=WINDOW,
            dt_ms=1.0,
            align="stimulus_time",
        )


def test_a_unit_that_was_not_observed_is_not_shown_as_silent(tmp_path: Path) -> None:
    # Observed until 20.5 s: the third trial, at 30 s, is not covered.
    path = _file(tmp_path / "a.nwb", observed=[[0.0, 15.0], [15.5, 20.5]])
    options = {"population": "population", "window_ms": (0.0, 2.0), "dt_ms": 1.0}
    with pytest.raises(ValueError, match=r"3 unit\(s\) were not observed .* 1 trial\(s\)"):
        recording_from_nwb(path, **options)
    assert recording_from_nwb(path, **options, trials=[0, 1]).n_trials == 2


def test_what_is_missing_is_named(tmp_path: Path) -> None:
    path = _file(tmp_path / "a.nwb", populations=False)
    options = {"window_ms": (0.0, 2.0), "dt_ms": 1.0}
    with pytest.raises(ValueError, match="has no column 'population'; it has"):
        recording_from_nwb(path, population="population", **options)
    with pytest.raises(ValueError, match="holds a list per row"):
        recording_from_nwb(path, population="spike_times", **options)
    with pytest.raises(ValueError, match="does not hold times"):
        recording_from_nwb(
            _file(tmp_path / "b.nwb"), population="population", align="condition", **options
        )
    empty = tmp_path / "empty.nwb"
    with pynwb.NWBHDF5IO(str(empty), "w") as io:
        io.write(pynwb.NWBFile("nothing", "id", datetime(2026, 1, 1, tzinfo=UTC)))
    with pytest.raises(ValueError, match="no table '/units'"):
        recording_from_nwb(empty, population="population", **options)


def _probe_file(path: Path, *, unit_electrodes, onset: float) -> Path:
    """Two electrode groups, A (electrodes 0 and 1) and B (electrode 2); one trial at 10 s."""
    nwb = pynwb.NWBFile("made-up session", "id", datetime(2026, 1, 1, tzinfo=UTC))
    device = nwb.create_device("probe")
    for name, n in (("A", 2), ("B", 1)):
        group = nwb.create_electrode_group(name, "made up", "somewhere", device)
        for _ in range(n):
            nwb.add_electrode(group=group, location="somewhere")
    nwb.add_trial_column("onset", "event of the trial")
    nwb.add_trial(start_time=10.0, stop_time=11.0, onset=onset)
    for electrodes in unit_electrodes:
        nwb.add_unit(spike_times=[10.5005], electrodes=electrodes)
    with pynwb.NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


def test_the_population_can_come_from_the_electrodes(tmp_path: Path) -> None:
    options = {"population": "electrodes.group_name", "window_ms": (0.0, 2.0), "dt_ms": 1.0}
    path = _probe_file(tmp_path / "a.nwb", unit_electrodes=[[2], [0, 1], [1]], onset=10.5)
    rec = recording_from_nwb(path, align="onset", **options)
    assert {name: grid.shape[2] for name, grid in rec.spikes.items()} == {"B": 1, "A": 2}
    assert _cells(rec.spikes["A"]) == {(0, 0, 0), (0, 0, 1)}
    straddling = _probe_file(tmp_path / "b.nwb", unit_electrodes=[[0], [1, 2]], onset=10.5)
    with pytest.raises(ValueError, match=r"unit 1: .* several 'group_name': \['A', 'B'\]"):
        recording_from_nwb(straddling, align="onset", **options)
    with pytest.raises(ValueError, match="only 'electrodes"):
        recording_from_nwb(path, **{**options, "population": "trials.onset"})
    without = _file(tmp_path / "c.nwb")
    with pytest.raises(ValueError, match="does not say which electrodes"):
        recording_from_nwb(without, **options)


def test_an_event_on_another_clock_is_refused(tmp_path: Path) -> None:
    # 0.5 s after the start of the trial, written as 0.5 instead of 10.5.
    options = {"population": "electrodes.group_name", "window_ms": (0.0, 2.0), "dt_ms": 1.0}
    for onset in (0.5, 11.5):
        path = _probe_file(tmp_path / f"{onset}.nwb", unit_electrodes=[[0]], onset=onset)
        with pytest.raises(ValueError, match="outside its own trial in 1 of 1"):
            recording_from_nwb(path, align="onset", **options)


def _laboratory_file(path: Path, *, electrodes=((0,), (2,), (1,)), times=None) -> Path:
    """A file laid out like DANDI 000207: regions on the electrodes, trials in a named table."""
    nwb = pynwb.NWBFile("made-up session", "id", datetime(2026, 1, 1, tzinfo=UTC))
    group = nwb.create_electrode_group("g", "d", "l", nwb.create_device("probe"))
    for region in ("amygdala", "amygdala", "hippocampus"):
        nwb.add_electrode(group=group, location=region)
    for rows, (_, spikes) in zip(electrodes, times or UNITS, strict=True):
        nwb.add_unit(spike_times=spikes, electrodes=list(rows))
    table = pynwb.epoch.TimeIntervals(
        name="encoding_table", description="trials under another name"
    )
    table.add_column("category", "category of the clip")
    for start, category in ((10.0, 0), (20.0, 2)):
        table.add_interval(start_time=start, stop_time=start + 1, category=category)
    nwb.add_time_intervals(table)
    with pynwb.NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


LABORATORY = {
    "population": "electrodes.location",
    "trials_table": "encoding_table",
    "window_ms": (0.0, 200.0),
    "dt_ms": 1.0,
}


def _one_electrode_per_unit(path: Path, rows=(0, 2, 1)) -> Path:
    """Rewrite the column of electrodes without its index, as MatNWB did in DANDI 000207."""
    import h5py

    with h5py.File(path, "r+") as handle:
        units = handle["units"]
        kept = dict(units["electrodes"].attrs)
        del units["electrodes_index"], units["electrodes"]
        units["electrodes"] = np.array(rows, dtype=np.int8)
        units["electrodes"].attrs.update(kept)
    return path


@pytest.mark.parametrize("indexed", [True, False])
def test_regions_of_the_electrodes_and_a_named_table_of_trials(tmp_path: Path, indexed) -> None:
    path = _laboratory_file(tmp_path / "a.nwb")
    if not indexed:
        _one_electrode_per_unit(path)
    rec = recording_from_nwb(path, **LABORATORY)
    assert list(rec.spikes) == ["amygdala", "hippocampus"]
    assert _cells(rec.spikes["amygdala"]) == {(0, 0, 0), (0, 105, 0), (1, 99, 0), (1, 100, 1)}
    assert _cells(rec.spikes["hippocampus"]) == {(0, 100, 0), (1, 103, 0)}
    assert trials_column(path, "category", trials_table="encoding_table") == [0, 2]
    only = recording_from_nwb(path, **LABORATORY, units=[1])
    assert list(only.spikes) == ["hippocampus"]


def test_the_tables_and_columns_to_choose_from_are_named(tmp_path: Path) -> None:
    path = _laboratory_file(tmp_path / "a.nwb")
    with pytest.raises(ValueError, match=r"no table '/intervals/trials'.*\['encoding_table'\]"):
        recording_from_nwb(path, **{**LABORATORY, "trials_table": "trials"})
    with pytest.raises(ValueError, match=r"write 'electrodes.<column>'.*electrodes.location"):
        recording_from_nwb(path, **{**LABORATORY, "population": "electrodes"})
    with pytest.raises(ValueError, match="has no column 'region'"):
        recording_from_nwb(path, **{**LABORATORY, "population": "electrodes.region"})
    with pytest.raises(ValueError, match="only 'electrodes"):
        recording_from_nwb(path, **{**LABORATORY, "population": "spike_times.location"})


def test_a_unit_without_one_region_is_refused(tmp_path: Path) -> None:
    # Unit 0 sees two electrodes of the same region, unit 1 two regions, unit 2 no electrode.
    path = _laboratory_file(tmp_path / "a.nwb", electrodes=((0, 1), (1, 2), ()))
    with pytest.raises(ValueError, match=r"unit 1: .* several 'location'"):
        recording_from_nwb(path, **LABORATORY)
    with pytest.raises(ValueError, match="unit 2: its electrodes are missing"):
        recording_from_nwb(path, **LABORATORY, units=[2])
    # Only the chosen units need a region.
    assert list(recording_from_nwb(path, **LABORATORY, units=[0]).spikes) == ["amygdala"]


def test_an_electrode_that_does_not_exist_is_refused(tmp_path: Path) -> None:
    # -1 would read the last electrode.
    path = _one_electrode_per_unit(_laboratory_file(tmp_path / "a.nwb"), rows=(0, -1, 3))
    for unit in (1, 2):
        with pytest.raises(ValueError, match=f"unit {unit}: .* not in their table"):
            recording_from_nwb(path, **LABORATORY, units=[unit])


def test_a_spike_time_that_is_not_a_number_does_not_vanish(tmp_path: Path) -> None:
    times = [("", [10.0005, np.nan]), ("", [10.1]), ("", [20.1])]
    path = _laboratory_file(tmp_path / "a.nwb", times=times)
    with pytest.raises(ValueError, match=r"1 spike time\(s\) .* not a number"):
        recording_from_nwb(path, **LABORATORY)
    assert recording_from_nwb(path, **LABORATORY, units=[1, 2]).n_trials == 2


def test_a_window_past_the_spikes_of_the_file_is_reported(tmp_path: Path) -> None:
    # The spikes of the file go from 10.0005 to 30.0 s; the trials start at 10, 20 and 30 s.
    # Only what the window covers counts: from 30.001 to 30.5 s in the third trial.
    options = {"population": "population", "dt_ms": 1.0}
    path = _file(tmp_path / "a.nwb")
    with pytest.warns(WindowMaybeUnobserved, match=r"1 of 3 window\(s\) .* up to 499 ms"):
        recording_from_nwb(path, window_ms=(1.0, 500.0), **options)
    # The spike at 30 s belongs to unit 2: it counts even when only unit 0 is read.
    with pytest.warns(WindowMaybeUnobserved, match=r"1 of 3 window\(s\) .* up to 499 ms"):
        recording_from_nwb(path, window_ms=(1.0, 500.0), units=[0], **options)
    # The whole window, 200 ms, comes before the first spike.
    with pytest.warns(WindowMaybeUnobserved, match="up to 200 ms"):
        recording_from_nwb(path, window_ms=(-200.0, 0.0), **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ObservationNotStated)
        recording_from_nwb(path, window_ms=(1.0, 500.0), trials=[0, 1], **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The file says when the units were observed: there is nothing to guess.
        told = _file(tmp_path / "b.nwb", observed=[[0.0, 40.0]])
        recording_from_nwb(told, window_ms=(1.0, 500.0), **options)


def _steady_file(path: Path, *, n_units: int, hole: bool) -> Path:
    """Units at 20 spikes per second for 60 s; with a hole, none fires from 30 to 32 s."""
    rng = np.random.default_rng(0)
    times = []
    for _ in range(n_units):
        spikes = np.sort(rng.uniform(0.0, 60.0, 1200))
        times.append(("", spikes[(spikes < 30.0) | (spikes > 32.0)] if hole else spikes))
    return _laboratory_file(path, electrodes=[(0,)] * n_units, times=times)


@pytest.mark.filterwarnings("ignore::neurovisnn.io.nir_adapter.EventsNotOnGrid")
def test_an_interruption_of_the_recording_is_reported(tmp_path: Path) -> None:
    # Trials at 10 and 20 s. Windows of 11.5 s: the second one ends 1.5 s into the hole.
    options = {**LABORATORY, "window_ms": (0.0, 11500.0)}
    path = _steady_file(tmp_path / "a.nwb", n_units=12, hole=True)
    with pytest.warns(WindowMaybeUnobserved, match=r"1 of 2 window\(s\) .* up to 15\d\d ms"):
        recording_from_nwb(path, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error", WindowMaybeUnobserved)
        # A window that stops before the hole, and the same file without a hole.
        recording_from_nwb(path, **{**options, "window_ms": (0.0, 9500.0)})
        recording_from_nwb(_steady_file(tmp_path / "b.nwb", n_units=12, hole=False), **options)
        # Two units may well pause together: no window is named, only the limit is told.
        recording_from_nwb(_steady_file(tmp_path / "c.nwb", n_units=2, hole=True), **options)


@pytest.mark.filterwarnings("ignore::neurovisnn.io.nir_adapter.EventsNotOnGrid")
def test_what_the_file_cannot_tell_is_always_said(tmp_path: Path) -> None:
    options = {**LABORATORY, "window_ms": (0.0, 500.0)}
    with pytest.warns(ObservationNotStated, match=r"with 9 unit\(s\), an interruption between"):
        recording_from_nwb(_steady_file(tmp_path / "a.nwb", n_units=9, hole=True), **options)
    # 12 units of 1200 spikes in 60 s: ln(14400 / 0.01) / 240 per s is 59.1 ms.
    with pytest.warns(ObservationNotStated, match="shorter than 60 ms, or of some units"):
        recording_from_nwb(_steady_file(tmp_path / "b.nwb", n_units=12, hole=False), **options)


@pytest.mark.filterwarnings("ignore::neurovisnn.io.nir_adapter.EventsNotOnGrid")
def test_the_user_can_say_when_the_units_were_observed(tmp_path: Path) -> None:
    # Two units, a hole from 30 to 32 s that nothing in the spikes proves.
    path = _steady_file(tmp_path / "a.nwb", n_units=2, hole=True)
    known = [(0.0, 30.0), (32.0, 60.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ObservationNotStated)
        warnings.simplefilter("error", WindowMaybeUnobserved)
        options = {**LABORATORY, "observed": known}
        assert recording_from_nwb(path, **{**options, "window_ms": (0.0, 9500.0)}).n_trials == 2
        with pytest.raises(ValueError, match=r"2 unit\(s\) .* 1 trial\(s\) \('observed'\)"):
            recording_from_nwb(path, **{**options, "window_ms": (0.0, 11500.0)})


@pytest.mark.parametrize(
    ("observed", "message"),
    [
        ([(0.0, np.nan)], "does not start before it stops"),
        ([(5.0, 4.0)], "does not start before it stops"),
        ([1.0, 2.0], "list of"),
        ([], "list of"),
    ],
)
def test_intervals_that_cannot_be_read_are_refused(tmp_path: Path, observed, message) -> None:
    path = _file(tmp_path / "a.nwb")
    with pytest.raises(ValueError, match=message):
        recording_from_nwb(
            path, population="population", window_ms=WINDOW, dt_ms=1.0, observed=observed
        )


def test_the_intervals_of_the_file_are_not_replaced(tmp_path: Path) -> None:
    path = _file(tmp_path / "a.nwb", observed=[[0.0, 40.0]])
    with pytest.raises(ValueError, match="leave 'observed' out"):
        recording_from_nwb(
            path, population="population", window_ms=WINDOW, dt_ms=1.0, observed=[(0.0, 40.0)]
        )


@pytest.mark.parametrize("observed", [None, [[0.0, 40.0]]])
def test_a_time_left_out_by_the_authors_is_refused(tmp_path: Path, observed) -> None:
    path = _file(tmp_path / "a.nwb", observed=observed)
    with pynwb.NWBHDF5IO(str(path), "a") as io:
        nwb = io.read()
        nwb.add_invalid_time_interval(start_time=20.1, stop_time=20.2)
        io.write(nwb)
    options = {"population": "population", "dt_ms": 1.0}
    with pytest.raises(ValueError, match=r"1 of 3 window\(s\) .* 'invalid_times'"):
        recording_from_nwb(path, window_ms=(0.0, 150.0), **options)
    # The windows that end where the interval starts, or start where it ends, do not meet it.
    assert recording_from_nwb(path, window_ms=(0.0, 100.0), **options).n_trials == 3
    assert recording_from_nwb(path, window_ms=(200.0, 300.0), **options).n_trials == 3
    assert recording_from_nwb(path, window_ms=(0.0, 150.0), trials=[0, 2], **options).n_trials == 2
