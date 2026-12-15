"""Spread between trials: quantiles, intervals, and what R2 and R3 write. Known answers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from neurovisnn.core import conditions, stats
from neurovisnn.core.draw import diagram_svg
from neurovisnn.core.model import Design, Epoch, Network, Population, Projection, Recording
from neurovisnn.core.pipeline import render_conditions
from neurovisnn.core.scene import Scene
from neurovisnn.core.timeline import FrameState, Timeline, frame_states
from neurovisnn.modules.circuit.derive import population_rate


@pytest.mark.parametrize(
    ("df", "expected"),
    # Two-sided 95 % critical values of Student's t, as printed in statistical tables.
    [(1, 12.7062), (2, 4.3027), (9, 2.2622), (19, 2.0930), (100, 1.9840)],
)
def test_student_quantile_agrees_with_the_tables(df: int, expected: float) -> None:
    assert stats.student_t_quantile(0.975, df) == pytest.approx(expected, abs=5e-5)


def test_student_quantile_refuses_what_it_does_not_compute() -> None:
    for p, df in ((0.5, 3), (1.0, 3), (0.975, 0)):
        with pytest.raises(ValueError, match="and df >= 1, got"):
            stats.student_t_quantile(p, df)


def test_the_student_interval_of_three_hand_made_trials() -> None:
    # Trials 0, 3 and 6: mean 3, sample sd 3, half-width t(0.975, 2) * 3 / sqrt(3).
    found = stats.mean_interval(np.array([[0.0, 5.0], [3.0, 5.0], [6.0, 5.0]]))
    assert found is not None and (found["n"], found["df"]) == (3, 2)
    assert found["mean"].tolist() == [3.0, 5.0]
    assert found["sd"].tolist() == [3.0, 0.0]
    assert found["half_width"][0] == pytest.approx(4.3027 * 3 / math.sqrt(3), abs=1e-3)
    assert found["half_width"][1] == 0.0


def test_one_trial_has_no_interval() -> None:
    assert stats.mean_interval(np.array([[1.0, 2.0]])) is None
    assert stats.bootstrap_interval(np.array([[1.0, 2.0]])) is None


def test_the_bootstrap_interval_is_repeatable_and_stays_within_the_trials() -> None:
    values = np.array([[0.0, 7.0], [3.0, 7.0], [6.0, 7.0], [9.0, 7.0]])
    first, second = stats.bootstrap_interval(values), stats.bootstrap_interval(values)
    assert first is not None and second is not None
    assert first["low"].tolist() == second["low"].tolist()
    assert 0.0 <= first["low"][0] < 4.5 < first["high"][0] <= 9.0
    # Trials that all agree leave nothing to resample.
    assert (first["low"][1], first["high"][1]) == (7.0, 7.0)
    other = stats.bootstrap_interval(values, seed=1)
    assert other is not None and other["seed"] == 1


def _network() -> Network:
    return Network.build(
        [Population("a", 2, "excitatory"), Population("b", 1, "inhibitory")],
        [Projection("a", "b", sign="excitatory", weight=1.0)],
        name="made-up",
    )


def _recording() -> Recording:
    """4 trials of 20 steps of 1 ms. Population a (2 units): both units spike at
    every step of the first half in the trials 0 and 2; one unit spikes at every
    step in the trials 1 and 3. Population b always spikes in the trials 1 and 3."""
    a = np.zeros((4, 20, 2), dtype=np.uint8)
    a[[0, 2], :10, :] = 1
    a[[1, 3], :, 0] = 1
    b = np.zeros((4, 20, 1), dtype=np.uint8)
    b[[1, 3]] = 1
    return Recording(dt_ms=1.0, spikes={"a": a, "b": b})


def test_the_rate_of_each_trial_and_its_mean() -> None:
    spikes = _recording().spikes["a"]
    rates = conditions.trial_rates(spikes, dt_ms=1.0, bin_ms=10.0)
    # Counted by hand: 20 spikes in 2 units x 10 ms is 1000 Hz; 10 spikes is 500 Hz.
    assert rates.tolist() == [[1000.0, 0.0], [500.0, 500.0], [1000.0, 0.0], [500.0, 500.0]]
    assert rates.mean(axis=0).tolist() == population_rate(spikes, 1.0, 10.0).tolist()
    with pytest.raises(ValueError, match="not a whole number of steps"):
        conditions.trial_rates(spikes, dt_ms=1.0, bin_ms=2.5)


def test_frames_carry_the_half_width_they_are_given() -> None:
    timeline = Timeline(10.0, {"a": np.array([10.0, 20.0])})
    states = list(
        frame_states(timeline, fps=5, slowdown=10.0, half_widths_hz={"a": np.array([1.0, 3.0])})
    )
    assert states[0].half_width_hz == {"a": 1.0}
    assert next(iter(frame_states(timeline, fps=5, slowdown=10.0))).half_width_hz == {}


def test_r2_writes_and_shows_the_spread_between_trials(tmp_path: Path) -> None:
    # The first condition mixes the two kinds of trials, so its trials differ.
    design = Design(epochs=[Epoch("all", 0.0, 20.0)], conditions=["x", "x", "y", "y"])
    scene = Scene(title="Made-up", narrative="R2", bin_ms=10.0, fps=5)
    render_conditions(_network(), _recording(), design, scene, tmp_path, video=False)
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    x, y = numbers["conditions"]
    # x, population a, first bin: trials at 1000 and 500 Hz. Mean 750, sample sd
    # 250 * sqrt(2), half-width t(0.975, 1) * sd / sqrt(2) = 12.7062 * 250.
    assert x["rates_hz"]["a"] == [750.0, 250.0]
    spread = x["between_trials"]["a"]
    assert spread["sd_hz"][0] == pytest.approx(250 * math.sqrt(2), abs=1e-5)
    assert spread["student_half_width_hz"][0] == pytest.approx(12.7062 * 250, abs=0.02)
    assert (x["student_df"], round(x["student_t"], 4)) == (1, 12.7062)
    # With two trials every resample has a mean of 500, 750 or 1000 Hz.
    assert 500.0 <= spread["bootstrap_low_hz"][0] <= 750.0 <= spread["bootstrap_high_hz"][0]
    # x, population b: one trial silent, one at 1000 Hz, in both bins.
    assert x["rates_hz"]["b"] == [500.0, 500.0]
    # y repeats the same pair of trials.
    assert y["between_trials"]["a"]["sd_hz"] == spread["sd_hz"]
    assert "not a test of a difference" in numbers["intervals"]["scope"]
    still = (tmp_path / "still.svg").read_text(encoding="utf-8")
    assert "\u00b1 95 % interval of the mean" in still and "Hz</text>" in still
    assert still.count(" \u00b1 ") == 1 + 2 * 2  # the subtitle, then two nodes in two panels


def test_a_condition_with_one_trial_says_it_has_no_interval(tmp_path: Path) -> None:
    design = Design(epochs=[Epoch("all", 0.0, 20.0)], conditions=["x", "y", "y", "y"])
    scene = Scene(title="Made-up", narrative="R2", bin_ms=10.0, fps=5)
    render_conditions(_network(), _recording(), design, scene, tmp_path, video=False)
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    x, y = numbers["conditions"]
    assert x["between_trials"] == {} and x["student_t"] is None
    assert y["student_df"] == 2
    still = (tmp_path / "still.svg").read_text(encoding="utf-8")
    assert "1 trials - no interval" in still and "3 trials - no interval" not in still
    # Only the nodes of the second panel carry an interval.
    assert still.count(" \u00b1 ") == 1 + 2


def test_a_value_with_its_interval_takes_two_lines_when_its_neighbour_is_close() -> None:
    network = Network.build(
        [Population(id="a", size=2, kind="generic"), Population(id="b", size=2, kind="generic")],
        [Projection(source="a", target="b")],
    )
    state = FrameState(
        index=0,
        t_ms=0.0,
        levels={"a": 0.5, "b": 0.5},
        values_hz={"a": 100.8, "b": 26.5},
        drive_levels={},
        bead_phase={},
        half_width_hz={"a": 24.8, "b": 7.9},
    )
    # One line is about 0.6 * 26 * 15 = 234 wide: no room at 180 apart, room at 600.
    close = diagram_svg(network, {"a": (300.0, 500.0), "b": (480.0, 500.0)}, state=state, radius=40)
    far = diagram_svg(network, {"a": (300.0, 500.0), "b": (900.0, 500.0)}, state=state, radius=40)
    assert ">100.8 \u00b1 24.8 Hz<" in far and ">26.5 \u00b1 7.9 Hz<" in far
    for line in (">100.8<", ">\u00b1 24.8 Hz<", ">26.5<", ">\u00b1 7.9 Hz<"):
        assert line in close and line not in far
    assert ">100.8 \u00b1 24.8 Hz<" not in close
    # Without an interval nothing is split, however close the nodes are.
    state.half_width_hz.clear()
    plain = diagram_svg(network, {"a": (300.0, 500.0), "b": (480.0, 500.0)}, state=state, radius=40)
    assert ">100.8 Hz<" in plain and ">26.5 Hz<" in plain
