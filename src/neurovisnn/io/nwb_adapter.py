"""NWB 2 files read as recordings.

Neurodata Without Borders (Ruebel et al. 2022, doi:10.7554/eLife.78362) stores
the sorted units of a session in the table ``/units``: one list of spike times
per unit, in seconds, on the clock of the session. Trials are rows of
``/intervals/trials``, or of another table of ``/intervals`` when the file names
its own. A recording is cut from them: one window around an event of each trial.

The tables are read directly with h5py; PyNWB is not needed. Files in the Zarr
backend are not read.

Requires the optional dependency: ``pip install "neurovisnn[nir]"`` (for h5py).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from neurovisnn.core.errors import MissingExtra
from neurovisnn.core.model import Recording
from neurovisnn.io.nir_adapter import EventCount
from neurovisnn.io.spike_times import STEP_TOLERANCE, grid_steps, recording_from_spike_times

__all__ = [
    "ObservationNotStated",
    "WindowMaybeUnobserved",
    "recording_from_nwb",
    "trials_column",
]

_INTERVALS = "intervals"
_COVER_TOLERANCE_S = 1e-9
#: Below this number of units, a silence of the whole file is too common to mean anything.
#: Chosen on published files, then tried unchanged on others, where real rests are
#: reported too: see references/recordings/check_silences.py.
_MIN_UNITS_FOR_SILENCES = 10
#: A silence is reported when fewer than this many as long are expected in the whole file.
_EXPECTED_SILENCES = 0.01


class ObservationNotStated(UserWarning):
    """The file does not say when its units were observed: some interruptions cannot be seen."""


class WindowMaybeUnobserved(UserWarning):
    """A window covers a time when the units of the file were perhaps not recorded."""


def _h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise MissingExtra("h5py", "nir") from exc
    return h5py


def _table(handle: Any, path: str) -> Any:
    if path not in handle:
        raise ValueError(f"the file has no table '/{path}'")
    return handle[path]


def _column(table: Any, name: str) -> np.ndarray:
    """A plain column of a table: one value per row."""
    if name not in table or name == "id":
        known = sorted(c for c in table if c != "id" and not c.endswith("_index"))
        raise ValueError(f"table '{table.name}' has no column '{name}'; it has {known}")
    if f"{name}_index" in table:
        raise ValueError(f"column '{name}' of '{table.name}' holds a list per row, not a value")
    data = table[name]
    kind = data.attrs.get("neurodata_type", b"")
    kind = kind.decode() if isinstance(kind, bytes) else str(kind)
    if kind == "DynamicTableRegion" or data.ndim != 1 or data.dtype.kind == "V":
        raise ValueError(f"column '{name}' of '{table.name}' does not hold one plain value per row")
    if kind == "EnumData":
        raise ValueError(f"column '{name}' of '{table.name}' is an enumeration, not read yet")
    h5py = _h5py()
    if h5py.check_string_dtype(data.dtype) is not None:
        return np.asarray(data.asstr()[:], dtype=object)
    if data.dtype.kind == "O":
        raise ValueError(f"column '{name}' of '{table.name}' holds references, not values")
    return np.asarray(data[:])


def _trials(handle: Any, name: str) -> Any:
    """The table of ``/intervals`` whose rows are the trials."""
    tables = sorted(handle[_INTERVALS]) if _INTERVALS in handle else []
    if name not in tables:
        raise ValueError(
            f"the file has no table '/{_INTERVALS}/{name}'; its tables of intervals are "
            f"{tables}: choose one with 'trials_table'"
        )
    return handle[_INTERVALS][name]


def _labels(
    handle: Any, table: Any, population: str, chosen: Sequence[int] | None
) -> tuple[list[int], list[str]]:
    """The chosen units and their population: a column of their table, or of their electrodes."""
    region, dot, column = population.partition(".")
    if not dot:
        if population == "electrodes" and population in table:
            raise ValueError(
                "'electrodes' points to another table: write 'electrodes.<column>', "
                "for instance 'electrodes.location'"
            )
        labels = _column(table, population)
        units = _rows(chosen, len(labels), "units")
        return units, [str(labels[u]) for u in units]
    if region != "electrodes":
        raise ValueError(f"'{population}': only 'electrodes.<column>' can follow a link")
    if "electrodes" not in table:
        raise ValueError("the units table does not say which electrodes recorded each unit")
    values = _column(handle[table["electrodes"].attrs["table"]], column)
    if "electrodes_index" in table:
        units = _rows(chosen, len(table["electrodes_index"]), "units")
        found = _ragged(table, "electrodes", units, dtype=np.int64)
    else:
        # Without an index, one electrode per unit: some published files are written so.
        electrodes = np.asarray(table["electrodes"][:], dtype=np.int64)
        units = _rows(chosen, len(electrodes), "units")
        found = [np.atleast_1d(electrodes[u]) for u in units]
    names = []
    for unit, rows in zip(units, found, strict=True):
        if not len(rows) or rows.min() < 0 or rows.max() >= len(values):
            raise ValueError(f"unit {unit}: its electrodes are missing or not in their table")
        several = {str(v) for v in values[rows]}
        if len(several) > 1:
            raise ValueError(
                f"unit {unit}: its electrodes have several '{column}': {sorted(several)}"
            )
        names.append(several.pop())
    return units, names


def _rows(chosen: Sequence[int] | None, n: int, what: str) -> list[int]:
    if chosen is None:
        return list(range(n))
    rows = [int(r) for r in chosen]
    wrong = [r for r in rows if not 0 <= r < n]
    if wrong or len(set(rows)) != len(rows):
        raise ValueError(f"{what} must be different rows between 0 and {n - 1}, got {rows}")
    return rows


def trials_column(
    path: str | Path,
    column: str,
    *,
    trials: Sequence[int] | None = None,
    trials_table: str = "trials",
) -> list[Any]:
    """Values of a column of the trials table, for instance the condition of each trial.

    ``trials`` and ``trials_table`` are those of :func:`recording_from_nwb`.
    """
    with _h5py().File(path, "r") as handle:
        values = _column(_trials(handle, trials_table), column)
    return [values[r] for r in _rows(trials, len(values), "trials")]


def recording_from_nwb(
    path: str | Path,
    *,
    population: str,
    window_ms: tuple[float, float],
    dt_ms: float,
    align: str = "start_time",
    trials: Sequence[int] | None = None,
    units: Sequence[int] | None = None,
    trials_table: str = "trials",
    observed: Sequence[tuple[float, float]] | None = None,
    counts: dict[str, EventCount] | None = None,
) -> Recording:
    """Cut a :class:`Recording` from the units and the trials of an NWB file.

    ``population`` is the column of the units table that says which population a
    unit belongs to; ``"electrodes.<column>"`` takes a column of the electrodes
    that recorded it, such as ``"electrodes.group_name"``. ``trials_table`` is the
    table of ``/intervals`` whose rows are the trials: ``"trials"``, the standard
    one, unless the file names its own. ``align`` is the column of that table that
    holds the event, in seconds, and ``window_ms`` the window around it:
    ``(-200, 500)`` starts 200 ms before. Time 0 of the recording is the start of
    the window.
    ``trials`` and ``units`` choose rows of the two tables; all by default.

    Spikes outside every window are not part of the recording and are not
    counted as lost. Spikes of a unit that share a step are merged, counted and
    reported by a warning. When two windows overlap, the spikes they share
    appear in both trials.

    An event outside its own trial is refused. Some published files hold the
    events of a trial on another clock than its start and the spikes: the
    window would be cut elsewhere in the session, and nothing on the picture
    would show it.

    A unit that was not observed during a window (column ``obs_intervals``)
    would look silent: this is refused, with the number of units and trials
    concerned. So is a window that meets an interval of ``/intervals/invalid_times``,
    the table of what its authors leave out of analysis.

    A file without ``obs_intervals`` does not say when the units were observed, and
    nothing in the spikes tells a short interruption, or one of a few units, from
    rest. If you know it from another source, give ``observed``: the intervals, in
    seconds on the clock of the session, during which all the chosen units were
    recorded; they are used like the column. Otherwise the units are taken as
    observed all along, and two warnings say what this is worth:

    - :class:`ObservationNotStated`, always: the shortest interruption that would
      be noticed, or that none would be, below 10 units;
    - :class:`WindowMaybeUnobserved`: how many windows cover a time when the
      recording had perhaps stopped, all units of the file together: before the
      first spike, after the last one, or a silence too long for the rate of the
      file. Leave these trials out with ``trials``, or shorten the window.
    """
    start_ms, stop_ms = window_ms
    duration_ms = float(stop_ms) - float(start_ms)
    n_steps = grid_steps(duration_ms, dt_ms)
    with _h5py().File(path, "r") as handle:
        table = _table(handle, "units")
        if "spike_times" not in table or "spike_times_index" not in table:
            raise ValueError("the units table holds no spike times")
        unit_rows, chosen = _labels(handle, table, population, units)
        rows_of_trials = _trials(handle, trials_table)
        events = _column(rows_of_trials, align)
        if events.dtype.kind not in "fiu":
            raise ValueError(f"column '{align}' of the trials table does not hold times")
        trial_rows = _rows(trials, len(events), "trials")
        if not unit_rows or not trial_rows:
            raise ValueError(f"{len(unit_rows)} unit(s) and {len(trial_rows)} trial(s): no spikes")
        bounds = [
            _column(rows_of_trials, name)[trial_rows].astype(float)
            for name in ("start_time", "stop_time")
        ]
        times = _ragged(table, "spike_times", unit_rows)
        stated = "obs_intervals" in table
        if stated and observed is not None:
            raise ValueError(
                "the file says when its units were observed (column 'obs_intervals'): "
                "leave 'observed' out"
            )
        spans = _ragged(table, "obs_intervals", unit_rows) if stated else None
        if observed is not None:
            spans = [_intervals(observed, "observed")] * len(unit_rows)
        invalid = _invalid_times(handle)
        # All the units of the file, not only the chosen ones.
        all_times = np.asarray(table["spike_times"][:], dtype=float) if spans is None else None
        n_units = len(table["spike_times_index"])

    # Sorting puts them last, where no window would find them: they would vanish unseen.
    unreadable = sum(int(np.isnan(t).sum()) for t in times)
    if unreadable:
        raise ValueError(f"{unreadable} spike time(s) of the chosen units are not a number")

    event_s = events[trial_rows].astype(float)
    if not np.isfinite(event_s).all():
        bad = [r for r, t in zip(trial_rows, event_s, strict=True) if not np.isfinite(t)]
        raise ValueError(
            f"{len(bad)} trial(s) have no time in '{align}' (rows {bad[:5]}...): "
            "leave them out with 'trials'"
        )
    # A missing bound (NaN) compares as false: it cannot contradict the event.
    outside = (event_s < bounds[0] - _COVER_TOLERANCE_S) | (
        event_s > bounds[1] + _COVER_TOLERANCE_S
    )
    if outside.any():
        k = int(np.argmax(outside))
        raise ValueError(
            f"'{align}' falls outside its own trial in {int(outside.sum())} of {len(event_s)} "
            f"trial(s) (trial {trial_rows[k]}: event at {event_s[k]:g} s, trial from "
            f"{bounds[0][k]:g} to {bounds[1][k]:g} s): it may not be on the clock of the session"
        )
    begin = event_s + start_ms / 1000.0
    # The grid may stop before the window does: an incomplete last step is left out.
    end = begin + n_steps * dt_ms / 1000.0
    _check_valid(invalid, begin, end)
    if spans is not None:
        _check_observed(spans, begin, end, "observed" if observed is not None else "obs_intervals")
    elif all_times is not None:
        _warn_not_stated(all_times, n_units)
        _warn_unobserved(_silences(all_times, n_units), begin, end)

    trains: dict[str, list[list[np.ndarray]]] = {}
    for name in dict.fromkeys(chosen):
        members = [np.sort(t) for t, label in zip(times, chosen, strict=True) if label == name]
        trains[name] = [[_cut(t, b, n_steps, dt_ms) for t in members] for b in begin]
    return recording_from_spike_times(trains, dt_ms=dt_ms, duration_ms=duration_ms, counts=counts)


def _cut(times_s: np.ndarray, begin_s: float, n_steps: int, dt_ms: float) -> np.ndarray:
    """Spikes of one window, in milliseconds from its start (``times_s`` sorted)."""
    # One step of margin on each side: the step decides what is inside, not the
    # rounding of a sum of seconds.
    step_s = dt_ms / 1000.0
    low, high = np.searchsorted(times_s, (begin_s - step_s, begin_s + (n_steps + 1) * step_s))
    ms = (times_s[low:high] - begin_s) * 1000.0
    step = np.floor(ms / dt_ms + STEP_TOLERANCE)
    return ms[(step >= 0) & (step < n_steps)]


def _ragged(table: Any, name: str, rows: list[int], dtype: Any = float) -> list[np.ndarray]:
    """The list of values of each chosen row of a column that holds lists."""
    ends = np.asarray(table[f"{name}_index"][:], dtype=np.int64)
    data = table[name]
    return [
        np.asarray(data[int(ends[r - 1]) if r else 0 : int(ends[r])], dtype=dtype) for r in rows
    ]


def _intervals(values: Any, name: str) -> np.ndarray:
    """Intervals as rows (start, stop). One that cannot be read would be ignored unseen."""
    rows = np.asarray(values, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 2:
        raise ValueError(f"'{name}' must be a list of (start, stop), in seconds")
    if not (rows[:, 0] < rows[:, 1]).all():
        raise ValueError(f"'{name}' holds an interval that does not start before it stops")
    return rows


def _invalid_times(handle: Any) -> np.ndarray:
    """What the authors of the file leave out of analysis: a standard table of NWB."""
    table = handle.get(f"{_INTERVALS}/invalid_times")
    if table is None or not len(table["start_time"]):
        return np.empty((0, 2))
    bounds = [_column(table, name) for name in ("start_time", "stop_time")]
    return _intervals(np.column_stack(bounds), "invalid_times")


def _check_valid(invalid: np.ndarray, begin: np.ndarray, end: np.ndarray) -> None:
    met = (
        (invalid[None, :, 0] < end[:, None] - _COVER_TOLERANCE_S)
        & (invalid[None, :, 1] > begin[:, None] + _COVER_TOLERANCE_S)
    ).any(axis=1)
    if met.any():
        raise ValueError(
            f"{int(met.sum())} of {len(begin)} window(s) meet a time that the file leaves out of "
            "analysis (table 'invalid_times'); choose other 'trials' or a shorter window"
        )


def _check_observed(
    observed: list[np.ndarray], begin: np.ndarray, end: np.ndarray, source: str
) -> None:
    units, trials = set(), set()
    for u, intervals in enumerate(observed):
        spans = intervals.reshape(-1, 2)
        covered = (
            (spans[None, :, 0] <= begin[:, None] + _COVER_TOLERANCE_S)
            & (spans[None, :, 1] >= end[:, None] - _COVER_TOLERANCE_S)
        ).any(axis=1)
        if not covered.all():
            units.add(u)
            trials.update(np.nonzero(~covered)[0].tolist())
    if units:
        raise ValueError(
            f"{len(units)} unit(s) were not observed during the whole window of some of "
            f"{len(trials)} trial(s) ('{source}'): they would look silent; choose "
            "other 'units', other 'trials' or a shorter window"
        )


def _shortest_silence_s(known: np.ndarray, n_units: int) -> float:
    """Length from which :func:`_silences` reports a silence; infinite when it reports none."""
    span = known[-1] - known[0] if known.size else 0.0
    if n_units < _MIN_UNITS_FOR_SILENCES or span <= 0:
        return np.inf
    return float(np.log(known.size / _EXPECTED_SILENCES) * span / known.size)


def _silences(times_s: np.ndarray, n_units: int) -> np.ndarray:
    """Times, as rows (start, stop), when the recording had perhaps stopped.

    ``times_s`` holds the spikes of all the units. If they came at random at a
    constant rate, ``n * exp(-rate * length)`` silences at least that long would
    be expected among ``n``. Real units fire in bursts and pause together: this is
    a reason to look at the file, not a test.
    """
    known = np.sort(times_s[np.isfinite(times_s)])
    if not known.size:
        return np.empty((0, 2))
    outside = np.array([(-np.inf, known[0]), (known[-1], np.inf)])
    (k,) = np.nonzero(np.diff(known) > _shortest_silence_s(known, n_units))
    return np.concatenate([outside, np.column_stack([known[k], known[k + 1]])])


def _warn_not_stated(times_s: np.ndarray, n_units: int) -> None:
    shortest = _shortest_silence_s(np.sort(times_s[np.isfinite(times_s)]), n_units)
    if np.isfinite(shortest):
        limit = (
            f"an interruption shorter than {np.ceil(shortest * 1000.0):.0f} ms, or of some units"
        )
    else:
        limit = f"with {n_units} unit(s), an interruption between the first and the last spike"
    warnings.warn(
        f"the file does not say when its units were observed (no column 'obs_intervals'): {limit} "
        "would not be noticed, and the units would look silent; if you know when they were "
        "recorded, give it with 'observed'",
        ObservationNotStated,
        stacklevel=3,
    )


def _warn_unobserved(silences: np.ndarray, begin: np.ndarray, end: np.ndarray) -> None:
    covered = np.zeros(len(begin))
    for start, stop in silences:
        covered = np.maximum(covered, np.minimum(end, stop) - np.maximum(begin, start))
    n_doubtful = int((covered > 0).sum())
    if n_doubtful:
        warnings.warn(
            f"{n_doubtful} of {len(begin)} window(s) cover a time when no unit of the file fires "
            "(before the first spike, after the last one, or a silence too long for the rate of "
            f"the file), by up to {covered.max() * 1000.0:.0f} ms, and the file has no column "
            "'obs_intervals': the recording had perhaps stopped there, and the units look "
            "silent; leave these trials out with 'trials' or shorten the window",
            WindowMaybeUnobserved,
            stacklevel=3,
        )
