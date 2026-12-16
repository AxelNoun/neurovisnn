"""From a timeline to frame states."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from neurovisnn.core.model import Epoch
from neurovisnn.core.timeline import Timeline, frame_count, frame_states


def _timeline() -> Timeline:
    return Timeline(
        step_ms=10.0,
        rates_hz={"a": np.array([0.0, 10.0, 20.0, 40.0]), "b": np.array([5.0, 5.0, 5.0, 5.0])},
        drives={("a", "b"): np.array([0.0, 1.0, 2.0, 4.0])},
        epochs=[Epoch("early", 0.0, 20.0), Epoch("late", 20.0, 40.0)],
    )


def test_frame_count() -> None:
    assert frame_count(600.0, fps=30, slowdown=10.0) == 180
    assert frame_count(40.0, fps=25, slowdown=1.0) == 1
    assert frame_count(1000.0, fps=30, slowdown=1.0) == 30


def test_problems() -> None:
    assert _timeline().problems() == []
    bad = Timeline(0.0, {"a": np.array([1.0, -1.0])}, {("a", "a"): np.array([1.0])})
    text = "\n".join(bad.problems())
    assert "step_ms must be > 0" in text
    assert "different lengths" in text
    assert "finite and >= 0" in text


def test_global_and_local_normalisation() -> None:
    levels, drive_levels, norms = _timeline().normalised("global")
    assert levels["a"].max() == 1.0 and levels["b"].max() == pytest.approx(0.125)
    assert drive_levels[("a", "b")].max() == 1.0
    assert norms["rate_hz:a"] == norms["rate_hz:b"] == 40.0
    levels, _, norms = _timeline().normalised("local")
    assert levels["a"].max() == 1.0 and levels["b"].max() == 1.0
    assert norms["rate_hz:b"] == 5.0


def test_silent_series_do_not_divide_by_zero() -> None:
    levels, _, _ = Timeline(1.0, {"a": np.zeros(3)}).normalised("local")
    assert levels["a"].tolist() == [0.0, 0.0, 0.0]


def test_a_frame_shows_the_bin_that_holds_its_time() -> None:
    # 40 ms slowed 10x at 50 fps: one frame every 2 ms of data time, 20 frames.
    states = list(frame_states(_timeline(), fps=50, slowdown=10.0))
    assert len(states) == 20
    assert [s.index for s in states] == list(range(20))
    assert states[0].t_ms == 0.0 and states[0].values_hz["a"] == 0.0
    assert states[5].t_ms == pytest.approx(10.0)
    assert [s.values_hz["a"] for s in states] == [0.0] * 5 + [10.0] * 5 + [20.0] * 5 + [40.0] * 5
    assert states[5].levels["a"] == pytest.approx(0.25)
    assert states[5].drive_levels[("a", "b")] == pytest.approx(0.25)


def test_a_response_is_never_shown_before_its_cause() -> None:
    # Silence until 20 ms, then a response: no frame before 20 ms may show any of it.
    timeline = Timeline(2.0, {"a": np.array([0.0] * 10 + [15.0] * 5 + [0.0] * 25)})
    states = list(frame_states(timeline, fps=30, slowdown=100.0))
    assert len(states) == 240
    for state in states:
        on = 20.0 - 1e-9 <= state.t_ms < 30.0 - 1e-9
        assert state.values_hz["a"] == (15.0 if on else 0.0), state.t_ms


@pytest.mark.parametrize("fps", [7, 24, 25, 30, 60])
@pytest.mark.parametrize("slowdown", [1.0, 3.0, 10.0, 100.0])
def test_bin_of_a_frame_against_exact_arithmetic(fps: int, slowdown: float) -> None:
    step = Fraction(1, 10)
    timeline = Timeline(float(step), {"a": np.arange(700.0)})
    for k, state in enumerate(frame_states(timeline, fps=fps, slowdown=slowdown)):
        exact = Fraction(k * 1000, fps) / Fraction(slowdown) // step
        assert state.values_hz["a"] == exact


def test_frames_carry_the_epoch_and_a_bead_phase() -> None:
    states = list(frame_states(_timeline(), fps=50, slowdown=10.0))
    assert states[0].epoch == "early" and states[10].epoch == "late"
    assert all(0.0 <= s.bead_phase[("a", "b")] < 1.0 for s in states)
    # Beads move at every frame, faster when the drive is higher.
    steps = np.diff([s.bead_phase[("a", "b")] for s in states])
    assert (steps > 0).all() and steps[-1] > steps[0]


def test_frames_are_repeatable() -> None:
    assert list(frame_states(_timeline())) == list(frame_states(_timeline()))
