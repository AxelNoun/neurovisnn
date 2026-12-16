"""From derived quantities to what each video frame shows.

A :class:`Timeline` holds, on a regular time grid, the firing rate of each
population and the drive of each projection. :func:`frame_states` turns it into
one :class:`FrameState` per video frame, computed from a virtual clock: frame
``k`` is the state at time ``k / fps`` of the video, never a capture of
something running in real time. The same inputs always give the same frames.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from neurovisnn.core.model import Epoch
from neurovisnn.core.vocab import Normalisation

__all__ = ["FrameState", "Timeline", "frame_count", "frame_states"]

ProjectionKey = tuple[str, str]


@dataclass
class Timeline:
    """Rates and drives in consecutive bins of ``step_ms``: value ``i`` covers
    ``[i * step_ms, (i + 1) * step_ms)``."""

    step_ms: float
    rates_hz: dict[str, np.ndarray]
    drives: dict[ProjectionKey, np.ndarray] = field(default_factory=dict)
    epochs: list[Epoch] = field(default_factory=list)
    #: What ``drives`` holds: ``"drive_proxy"`` or ``"synaptic_input"``.
    drive_quantity: str = "drive_proxy"
    #: Unit of ``drives`` when they are synaptic inputs.
    drive_unit: str | None = None

    @property
    def n_steps(self) -> int:
        return len(next(iter(self.rates_hz.values())))

    @property
    def duration_ms(self) -> float:
        return self.n_steps * self.step_ms

    def problems(self) -> list[str]:
        out: list[str] = []
        if not self.step_ms > 0:
            out.append(f"step_ms must be > 0, got {self.step_ms!r}")
        if not self.rates_hz:
            return [*out, "the timeline holds no rate"]
        lengths = {len(v) for v in self.rates_hz.values()} | {len(v) for v in self.drives.values()}
        if len(lengths) > 1:
            out.append(f"series have different lengths: {sorted(lengths)}")
        for name, series in [*self.rates_hz.items(), *self.drives.items()]:
            arr = np.asarray(series, dtype=float)
            if not np.isfinite(arr).all() or (arr < 0).any():
                out.append(f"series {name!r} must be finite and >= 0")
        return out

    def normalised(
        self, mode: Normalisation = "global"
    ) -> tuple[dict[str, np.ndarray], dict[ProjectionKey, np.ndarray], dict[str, float]]:
        """Scale rates and drives to [0, 1].

        ``global`` divides every series by the largest value over all
        populations (resp. projections), so fill levels are comparable between
        nodes. ``local`` divides each series by its own maximum, so every node
        uses its full range and levels are *not* comparable between nodes. The
        mode must be shown on whatever is rendered.
        """

        def scale(series: dict, prefix: str) -> tuple[dict, dict[str, float]]:
            norms: dict[str, float] = {}
            if not series:
                return {}, norms
            overall = max(float(np.max(v)) for v in series.values()) or 1.0
            scaled = {}
            for key, values in series.items():
                top = overall if mode == "global" else (float(np.max(values)) or 1.0)
                scaled[key] = np.asarray(values, dtype=float) / top
                label = key if isinstance(key, str) else "->".join(key)
                norms[f"{prefix}:{label}"] = top
            return scaled, norms

        levels, rate_norms = scale(self.rates_hz, "rate_hz")
        drive_levels, drive_norms = scale(self.drives, "drive")
        return levels, drive_levels, {**rate_norms, **drive_norms}


@dataclass(frozen=True)
class FrameState:
    """Everything one frame shows."""

    index: int
    t_ms: float
    levels: dict[str, float]
    values_hz: dict[str, float]
    drive_levels: dict[ProjectionKey, float]
    bead_phase: dict[ProjectionKey, float]
    epoch: str | None = None
    #: Half-width of the interval of each rate, in Hz, when the caller gives one.
    half_width_hz: dict[str, float] = field(default_factory=dict)


def frame_count(duration_ms: float, fps: int, slowdown: float) -> int:
    """Number of frames of a video slowed ``slowdown`` times."""
    return max(1, math.ceil(duration_ms / 1000.0 * slowdown * fps - 1e-9))


def _step_at(t_ms: float, step_ms: float, n_steps: int) -> int:
    """The bin that holds ``t_ms``. The tolerance absorbs the rounding of a bin edge."""
    return min(int(t_ms / step_ms + 1e-9), n_steps - 1)


def frame_states(
    timeline: Timeline,
    *,
    fps: int = 30,
    slowdown: float = 10.0,
    normalisation: Normalisation = "global",
    bead_cycles_per_second: float = 0.6,
    scaled: tuple[dict[str, np.ndarray], dict[ProjectionKey, np.ndarray]] | None = None,
    half_widths_hz: dict[str, np.ndarray] | None = None,
) -> Iterator[FrameState]:
    """Yield the state of every frame, in order.

    A frame shows the rates of the bin that holds its time, unchanged: the numbers
    on the picture are those of ``numbers.json``. Nothing is interpolated between
    two bins, which would show a response before the stimulus that causes it.

    Beads advance faster on an edge whose drive is higher: their phase is the
    running sum of ``0.15 + 0.85 * drive_level``.

    ``scaled`` gives the levels and the drive levels, already in [0, 1], in
    place of those of ``normalisation``: several timelines shown together must
    be divided by the same numbers (see :mod:`neurovisnn.core.conditions`).
    ``half_widths_hz`` gives, on the grid of the timeline, the half-width of
    the interval of each rate; it is read like the rate itself.
    """
    if scaled is None:
        levels, drive_levels, _ = timeline.normalised(normalisation)
    else:
        levels, drive_levels = scaled
    phase = {key: 0.0 for key in timeline.drives}
    n_frames = frame_count(timeline.duration_ms, fps, slowdown)
    for k in range(n_frames):
        t_ms = k / fps * 1000.0 / slowdown
        step = _step_at(t_ms, timeline.step_ms, timeline.n_steps)
        drive_now = {key: float(v[step]) for key, v in drive_levels.items()}
        for key, level in drive_now.items():
            phase[key] = (phase[key] + (0.15 + 0.85 * level) * bead_cycles_per_second / fps) % 1.0
        epoch = next((e.name for e in timeline.epochs if e.start_ms <= t_ms < e.end_ms), None)
        yield FrameState(
            index=k,
            t_ms=t_ms,
            levels={pid: float(v[step]) for pid, v in levels.items()},
            values_hz={pid: float(v[step]) for pid, v in timeline.rates_hz.items()},
            drive_levels=drive_now,
            bead_phase=dict(phase),
            epoch=epoch,
            half_width_hz={pid: float(v[step]) for pid, v in (half_widths_hz or {}).items()},
        )
