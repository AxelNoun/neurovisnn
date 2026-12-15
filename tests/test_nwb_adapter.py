"""NWB files. They are written by PyNWB; the expected cells are written by hand."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("h5py")
pynwb = pytest.importorskip("pynwb")

from neurovisnn.core.model import Design  # noqa: E402
from neurovisnn.io.nir_adapter import EventsNotOnGrid  # noqa: E402
from neurovisnn.io.nwb_adapter import recording_from_nwb, trials_column  # noqa: E402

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
