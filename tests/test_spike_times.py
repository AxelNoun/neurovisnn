"""Lists of spike times on a time grid. Every expected cell is written by hand."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from neurovisnn.io.nir_adapter import EventsNotOnGrid
from neurovisnn.io.spike_times import grid_steps, recording_from_spike_times


def _cells(grid: np.ndarray) -> set[tuple[int, int, int]]:
    return {tuple(int(v) for v in row) for row in np.argwhere(grid)}


def test_each_spike_lands_in_the_step_that_holds_it() -> None:
    trains = {
        "a": [[[0.0, 1.9], [2.0]], [[], [5.999]]],  # two trials, two units
        "b": [[[4.0]], [[0.5]]],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is lost: no warning
        rec = recording_from_spike_times(trains, dt_ms=1.0, duration_ms=6.0)
    assert rec.spikes["a"].shape == (2, 6, 2) and rec.spikes["b"].shape == (2, 6, 1)
    assert _cells(rec.spikes["a"]) == {(0, 0, 0), (0, 1, 0), (0, 2, 1), (1, 5, 1)}
    assert _cells(rec.spikes["b"]) == {(0, 4, 0), (1, 0, 0)}


def test_what_is_lost_is_counted() -> None:
    counts = {}
    # -0.1 and 6.0 are outside [0, 6); 2.1 and 2.9 share a step.
    with pytest.warns(EventsNotOnGrid, match=r"of 5 spikes, 2 are outside .* 1 share"):
        rec = recording_from_spike_times(
            {"a": [[[-0.1, 2.1, 2.9, 5.0, 6.0]]]}, dt_ms=1.0, duration_ms=6.0, counts=counts
        )
    count = counts["a"]
    assert (count.n_events, count.n_outside_window, count.n_merged) == (5, 2, 1)
    assert _cells(rec.spikes["a"]) == {(0, 2, 0), (0, 5, 0)}


def test_rounding_does_not_move_a_spike_to_the_step_before() -> None:
    assert 0.3 / 0.1 < 3  # the trap: 0.3 ms is the start of step 3
    times = [k / 10 for k in range(30)]
    rec = recording_from_spike_times({"a": [[times]]}, dt_ms=0.1, duration_ms=3.0)
    assert rec.spikes["a"].sum() == 30


def test_an_incomplete_last_step_is_left_out() -> None:
    assert grid_steps(10.0, 3.0) == 3
    for duration, dt in ((0.5, 1.0), (float("inf"), 1.0), (10.0, 0.0)):
        with pytest.raises(ValueError):
            grid_steps(duration, dt)


def test_what_cannot_be_a_recording_is_refused() -> None:
    with pytest.raises(ValueError, match="disagree on the units"):
        recording_from_spike_times({"a": [[[1.0]], [[1.0], [2.0]]]}, dt_ms=1.0, duration_ms=5.0)
    with pytest.raises(ValueError, match="trial 0, unit 1: a time is not a number"):
        recording_from_spike_times({"a": [[[1.0], [np.nan]]]}, dt_ms=1.0, duration_ms=5.0)
    with pytest.raises(MemoryError, match="GiB"):
        recording_from_spike_times({"a": [[[1.0]] * 2000]}, dt_ms=0.001, duration_ms=1000.0)
