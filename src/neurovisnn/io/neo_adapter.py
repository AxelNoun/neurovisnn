"""Neo blocks read as recordings.

Neo (Garcia et al. 2014, doi:10.3389/fninf.2014.00010) holds spike trains in
``Segment`` objects grouped in a ``Block``. Here a segment is a trial and a
spike train is a unit.

This file does not import Neo: it reads the objects it is given. Install Neo
yourself to read its many file formats, then pass the block.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from neurovisnn.core.model import Recording
from neurovisnn.io.nir_adapter import EventCount
from neurovisnn.io.spike_times import recording_from_spike_times

__all__ = ["recording_from_neo"]

_TIME_TOLERANCE_MS = 1e-6


def _ms(quantity: Any) -> Any:
    """A Neo quantity in milliseconds, without its unit."""
    return quantity.rescale("ms").magnitude


def recording_from_neo(
    block: Any,
    *,
    dt_ms: float,
    population: str | Callable[[Any], str] = "population",
    duration_ms: float | None = None,
    counts: dict[str, EventCount] | None = None,
) -> Recording:
    """Convert a ``neo.Block`` into a :class:`Recording`, one trial per segment.

    ``population`` says which population a spike train belongs to: the name of
    an annotation of the trains, or a function that takes a train and returns a
    text. Many files hold no such annotation: add it with
    ``train.annotate(population="...")`` before the call. Units are matched
    between segments by their place in ``segment.spiketrains``: every segment must
    hold the same populations in the same order, and the same train names when
    there are names.

    Times are counted from the ``t_start`` of the segment, which its trains
    share. The trial lasts until their ``t_stop``. Segments of different lengths
    need ``duration_ms``; it cannot be longer than the shortest segment, since
    the missing part would be drawn as silence.
    The units are taken as observed from ``t_start`` to ``t_stop``: Neo trains do
    not say otherwise. If the recording stopped in between, leave the segment out.

    Raises ``ValueError`` listing every problem found. Lost spikes are counted
    as in :func:`neurovisnn.io.spike_times.recording_from_spike_times`.
    """
    segments = list(block.segments)
    if not segments or not any(len(s.spiketrains) for s in segments):
        raise ValueError("the block holds no spike train")

    def label(train: Any) -> str | None:
        found = population(train) if callable(population) else train.annotations.get(population)
        return None if found is None else str(found)

    problems: list[str] = []
    first: list[tuple[str | None, str | None]] = []
    lengths: list[float] = []
    unnamed: dict[int, list[int]] = {}
    for k, segment in enumerate(segments):
        trains = list(segment.spiketrains)
        units = [(label(t), t.name) for t in trains]
        missing = sum(name is None for name, _ in units)
        if missing:
            unnamed.setdefault(missing, []).append(k)
        if k == 0:
            first = units
        elif units != first:
            problems.append(
                f"segment {k}: its {len(units)} spike trains do not match the {len(first)} of "
                "segment 0 (population and name, in order)"
            )
        spans = np.array([(float(_ms(t.t_start)), float(_ms(t.t_stop))) for t in trains])
        if len(spans):
            if np.ptp(spans, axis=0).max() > _TIME_TOLERANCE_MS:
                problems.append(f"segment {k}: its spike trains do not share t_start and t_stop")
            lengths.append(float(spans[:, 1].min() - spans[:, 0].max()))
    # One line for all the segments alike: a block may hold hundreds of them.
    for missing, where in unnamed.items():
        shown = ", ".join(map(str, where[:3])) + (", ..." if len(where) > 3 else "")
        if callable(population):
            advice = "the function: it must return a text for every train"
        else:
            advice = (
                f"annotation '{population}': add it with train.annotate({population}=...), "
                "or pass a function"
            )
        problems.append(
            f"{len(where)} segment(s) ({shown}): {missing} spike train(s) get no population "
            f"from {advice}"
        )
    if lengths:
        if duration_ms is None:
            if max(lengths) - min(lengths) > _TIME_TOLERANCE_MS:
                problems.append(
                    f"segments last from {min(lengths):g} to {max(lengths):g} ms: "
                    "pass duration_ms, at most the shortest"
                )
            duration_ms = min(lengths)
        elif duration_ms > min(lengths) + _TIME_TOLERANCE_MS:
            problems.append(
                f"duration_ms = {duration_ms:g} is longer than the shortest segment "
                f"({min(lengths):g} ms)"
            )
    if problems:
        raise ValueError("the block cannot be read:\n" + "\n".join(f"  - {p}" for p in problems))

    names = list(dict.fromkeys(str(name) for name, _ in first))
    trials: dict[str, list[list[np.ndarray]]] = {name: [] for name in names}
    for segment in segments:
        rows: dict[str, list[np.ndarray]] = {name: [] for name in names}
        for (name, _), train in zip(first, segment.spiketrains, strict=True):
            start = float(_ms(train.t_start))
            rows[str(name)].append(np.asarray(_ms(train.times), dtype=float) - start)
        for name in names:
            trials[name].append(rows[name])
    assert duration_ms is not None
    return recording_from_spike_times(trials, dt_ms=dt_ms, duration_ms=duration_ms, counts=counts)
