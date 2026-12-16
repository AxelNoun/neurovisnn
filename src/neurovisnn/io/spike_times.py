"""Lists of spike times put on the time grid of a :class:`Recording`.

Shared by the adapters whose format stores spike times (Neo, NWB). A time goes
to the step ``floor(t / dt)``, as in :mod:`neurovisnn.io.nir_adapter`, and
nothing is dropped silently: spikes outside the window and spikes that share a
step are counted, and a warning gives both counts. Rounding down makes a spike half a
step early on average: the recording says so with ``spike_phase = 0.5``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np

from neurovisnn.core.model import Recording
from neurovisnn.io.nir_adapter import EventCount, EventsNotOnGrid

__all__ = ["STEP_TOLERANCE", "grid_steps", "recording_from_spike_times"]

_MAX_BYTES = 1 << 30
#: A time that is a whole number of steps must not fall one step early because
#: of rounding; the tolerance is in steps.
STEP_TOLERANCE = 1e-6


def grid_steps(duration_ms: float, dt_ms: float) -> int:
    """Number of whole steps in a window; an incomplete last step is left out."""
    if not (np.isfinite(dt_ms) and dt_ms > 0):
        raise ValueError(f"dt_ms must be > 0, got {dt_ms!r}")
    if not np.isfinite(duration_ms):
        raise ValueError(f"the window must have a finite length, got {duration_ms!r} ms")
    n_steps = int(np.floor(duration_ms / dt_ms + STEP_TOLERANCE))
    if n_steps < 1:
        raise ValueError(f"a window of {duration_ms} ms holds no step of {dt_ms} ms")
    return n_steps


def recording_from_spike_times(
    trains: Mapping[str, Sequence[Sequence[np.ndarray]]],
    *,
    dt_ms: float,
    duration_ms: float,
    counts: dict[str, EventCount] | None = None,
) -> Recording:
    """Build a recording from ``trains[population][trial][unit]``, times in milliseconds.

    Times are counted from the start of the trial. Each population has the same
    trials, and the same units in every trial. When spikes fall outside
    ``[0, duration_ms)`` or share a step with another spike of the same unit, an
    :class:`EventsNotOnGrid` warning says how many. Pass a dictionary as
    ``counts`` to get the counts of every population.
    """
    n_steps = grid_steps(duration_ms, dt_ms)
    cells = sum(len(t) * n_steps * len(t[0]) for t in trains.values() if len(t))
    if cells > _MAX_BYTES:
        raise MemoryError(
            f"these trials at dt = {dt_ms} ms need {cells / 2**30:.1f} GiB: "
            "take fewer trials or units, a shorter window or a larger dt_ms"
        )
    spikes: dict[str, np.ndarray] = {}
    for pid, trials in trains.items():
        sizes = {len(trial) for trial in trials}
        if len(sizes) != 1:
            raise ValueError(f"population '{pid}': trials disagree on the units: {sorted(sizes)}")
        grid = np.zeros((len(trials), n_steps, sizes.pop()), dtype=np.uint8)
        n_events = n_inside = 0
        for k, trial in enumerate(trials):
            for unit, times in enumerate(trial):
                times = np.asarray(times, dtype=float)
                if np.isnan(times).any():
                    raise ValueError(
                        f"population '{pid}', trial {k}, unit {unit}: a time is not a number"
                    )
                step = np.floor(times / dt_ms + STEP_TOLERANCE)
                inside = (step >= 0) & (step < n_steps)
                grid[k, step[inside].astype(np.int64), unit] = 1
                n_events += times.size
                n_inside += int(inside.sum())
        count = EventCount(
            n_events=n_events,
            n_outside_window=n_events - n_inside,
            n_merged=n_inside - int(grid.sum()),
        )
        if counts is not None:
            counts[pid] = count
        if count.n_outside_window or count.n_merged:
            warnings.warn(
                f"population '{pid}': of {count.n_events} spikes, {count.n_outside_window} are "
                f"outside the window [0, {duration_ms:g}) ms and were left out, {count.n_merged} "
                f"share a step of {dt_ms:g} ms with another spike of the same unit and were "
                "merged with it",
                EventsNotOnGrid,
                stacklevel=3,
            )
        spikes[pid] = grid
    return Recording(dt_ms=dt_ms, spikes=spikes, spike_phase=0.5).validate()
