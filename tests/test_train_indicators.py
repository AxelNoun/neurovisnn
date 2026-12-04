"""Oracles of the ``train`` module: cases whose answer is known before the code runs.

Each oracle is built so that the expected value is obtained by counting or by
elementary algebra, written out in the test. No value below comes from running
the functions under test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neurovisnn.modules.train.indicators import (
    DEFAULT_ALERT_WINDOW,
    DEFAULT_SPARSITY_WINDOW,
    DEFAULT_TAU_DEAD,
    DEFAULT_TAU_SAT,
    DEFAULT_TAU_TGS,
    MIN_GRADIENT_FLOOR,
    dead_mask,
    dead_neuron_ratio,
    layer_sparsity,
    saturation_alert,
    sparsity_rolling_mean,
    spike_fraction,
    temporal_gradient_signature,
)

# ---------------------------------------------------------------------------
# Dead neuron ratio
# ---------------------------------------------------------------------------


def _counted_spikes() -> np.ndarray:
    """10 units, 2 trials of 100 steps: unit k spikes on exactly k steps in total."""
    spikes = np.zeros((2, 100, 10), dtype=np.uint8)
    for k in range(10):
        # k spikes spread over the two trials, so that trials have to be pooled.
        first = k // 2
        spikes[0, :first, k] = 1
        spikes[1, : k - first, k] = 1
    return spikes


def test_oracle_dead_neuron_ratio() -> None:
    spikes = _counted_spikes()
    # 200 steps in total: unit k has a fraction of k / 200.
    np.testing.assert_allclose(spike_fraction(spikes), np.arange(10) / 200, rtol=0, atol=1e-15)
    # tau = 0.01 = 2 / 200. Strictly below: k = 0 and k = 1 only; k = 2 is exactly at tau.
    assert DEFAULT_TAU_DEAD == 0.01
    assert dead_mask(spikes).tolist() == [True, True] + [False] * 8
    assert dead_neuron_ratio(spikes) == pytest.approx(2 / 10)


def test_dead_neuron_ratio_extremes() -> None:
    silent = np.zeros((3, 20, 4), dtype=np.uint8)
    active = np.ones((3, 20, 4), dtype=np.uint8)
    assert dead_neuron_ratio(silent) == 1.0
    assert dead_neuron_ratio(active) == 0.0
    # tau = 0: nothing is strictly below 0, even a silent unit.
    assert dead_neuron_ratio(silent, tau_dead=0.0) == 0.0


def test_a_step_counts_once_whatever_the_number_of_spikes() -> None:
    # One unit, 4 steps, 3 spikes in the first step: a fraction of 1/4, not 3/4.
    spikes = np.zeros((1, 4, 1), dtype=np.uint8)
    spikes[0, 0, 0] = 3
    assert spike_fraction(spikes).tolist() == [0.25]


def test_trials_are_pooled_not_merged() -> None:
    # One unit spikes at every step of 1 trial out of 4: a fraction of 1/4.
    # Merging the trials with a logical OR would give 1.
    spikes = np.zeros((4, 10, 1), dtype=np.uint8)
    spikes[2, :, 0] = 1
    assert spike_fraction(spikes).tolist() == [0.25]
    assert dead_neuron_ratio(spikes, tau_dead=0.30) == 1.0


def test_dead_neuron_ratio_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="trials, steps, units"):
        dead_neuron_ratio(np.zeros((10, 4)))
    with pytest.raises(ValueError, match="no unit"):
        dead_neuron_ratio(np.zeros((2, 10, 0)))
    with pytest.raises(ValueError, match="no time step"):
        dead_neuron_ratio(np.zeros((0, 10, 4)))
    with pytest.raises(ValueError, match="no time step"):
        dead_neuron_ratio(np.zeros((2, 0, 4)))
    for tau in (-0.1, 1.5):
        with pytest.raises(ValueError, match="tau_dead"):
            dead_neuron_ratio(np.zeros((1, 10, 4)), tau_dead=tau)


# ---------------------------------------------------------------------------
# Layer sparsity
# ---------------------------------------------------------------------------


def _stepped_activity() -> np.ndarray:
    """8 units, 1 trial, 4 steps with 0, 2, 4 and 8 active units."""
    spikes = np.zeros((1, 4, 8), dtype=np.uint8)
    for step, n_active in enumerate((0, 2, 4, 8)):
        spikes[0, step, :n_active] = 1
    return spikes


def test_oracle_layer_sparsity() -> None:
    trace = layer_sparsity(_stepped_activity())
    # 1 - active / 8 at each step.
    assert trace.shape == (1, 4)
    assert trace[0].tolist() == [1.0, 0.75, 0.5, 0.0]
    # (1 + 0.75 + 0.5 + 0) / 4
    assert sparsity_rolling_mean(trace[0]) == pytest.approx(0.5625)
    # The window keeps the most recent steps: (0.5 + 0) / 2
    assert sparsity_rolling_mean(trace[0], window=2) == pytest.approx(0.25)


def test_sparsity_is_computed_trial_by_trial() -> None:
    # 10 units. Trial 0: units 0 to 4 active; trial 1: units 3 to 7 active.
    # Each trial has 5 active units out of 10: sparsity 0.5 for both.
    # A logical OR over the trials would see 8 active units and give 0.2.
    spikes = np.zeros((2, 1, 10), dtype=np.uint8)
    spikes[0, 0, :5] = 1
    spikes[1, 0, 3:8] = 1
    assert layer_sparsity(spikes)[:, 0].tolist() == [0.5, 0.5]


def test_sparsity_of_a_layer_without_units_is_one() -> None:
    # Convention kept from neurovis3d: nothing can be active.
    assert layer_sparsity(np.zeros((1, 3, 0))).tolist() == [[1.0, 1.0, 1.0]]


def test_saturation_alert() -> None:
    assert (DEFAULT_SPARSITY_WINDOW, DEFAULT_TAU_SAT, DEFAULT_ALERT_WINDOW) == (100, 0.50, 500)
    saturated = np.full(500, 0.2)
    healthy = np.full(500, 0.9)
    assert saturation_alert(saturated) is True
    assert saturation_alert(healthy) is False
    # Fewer steps than the alert window: no alert, however saturated.
    assert saturation_alert(np.full(499, 0.0)) is False
    # Only the last 500 steps count: 300 healthy steps followed by 500 saturated ones.
    assert saturation_alert(np.concatenate([np.full(300, 0.9), saturated])) is True
    # Strict inequality: a mean exactly at tau_sat is not an alert.
    assert saturation_alert(np.full(500, 0.5)) is False


def test_sparsity_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="trials, steps, units"):
        layer_sparsity(np.zeros((4, 8)))
    with pytest.raises(ValueError, match="one-dimensional"):
        sparsity_rolling_mean(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="empty"):
        sparsity_rolling_mean(np.zeros(0))
    with pytest.raises(ValueError, match="window"):
        sparsity_rolling_mean(np.zeros(4), window=0)
    with pytest.raises(ValueError, match="alert_window"):
        saturation_alert(np.zeros(4), alert_window=0)


# ---------------------------------------------------------------------------
# Temporal gradient signature
# ---------------------------------------------------------------------------


def _exponential(rate: float, n_steps: int, amplitude: float = 1.0) -> np.ndarray:
    """g(t) = amplitude * exp(rate * t) for t = 1 .. n_steps."""
    return amplitude * np.exp(rate * np.arange(1, n_steps + 1, dtype=np.float64))


def test_oracle_temporal_gradient_signature() -> None:
    # log g(t) = log 2 - 0.1 t is a straight line of slope -0.1: the regression
    # returns -0.1 whatever the window.
    result = temporal_gradient_signature(_exponential(-0.1, 40, amplitude=2.0))
    assert result.slope == pytest.approx(-0.1, abs=1e-12)
    # K = 40 // 2 = 20 last steps: 21 to 40.
    assert (result.num_terms, result.window_start, result.window_end) == (20, 21, 40)
    # Smallest value: 2 exp(-4) = 0.037, far above the floor of 1e-12.
    assert result.num_floored == 0
    assert DEFAULT_TAU_TGS == 0.05
    assert result.regime == "vanishing" and result.alert is True


def test_signature_regimes() -> None:
    exploding = temporal_gradient_signature(_exponential(0.1, 50))
    assert exploding.slope == pytest.approx(0.1, abs=1e-12)
    assert exploding.regime == "exploding" and exploding.alert is True
    stable = temporal_gradient_signature(np.ones(20))
    assert stable.slope == 0.0 and stable.regime == "stable" and stable.alert is False
    # A slope of 0.02 is stable at the default threshold and exploding at 0.01.
    small = _exponential(0.02, 50)
    assert temporal_gradient_signature(small).regime == "stable"
    assert temporal_gradient_signature(small, tau_tgs=0.01).regime == "exploding"


def test_signature_window() -> None:
    odd = temporal_gradient_signature(np.ones(51))
    # K = 51 // 2 = 25: steps 27 to 51.
    assert (odd.num_terms, odd.window_start, odd.window_end) == (25, 27, 51)
    # Only the window is read: a jump before it does not change the slope.
    norms = _exponential(-0.1, 40)
    norms[:20] = 1e6
    assert temporal_gradient_signature(norms).slope == pytest.approx(-0.1, abs=1e-12)


def test_signature_of_two_or_three_steps_is_a_chord() -> None:
    # K = 1: no regression on one point. The value is log g(T) - log g(T-1),
    # and the window is reported as the single step T, as in neurovis3d.
    two = temporal_gradient_signature(np.array([1.0, np.e]))
    assert two.slope == pytest.approx(1.0, abs=1e-12)
    assert (two.num_terms, two.window_start, two.window_end) == (1, 2, 2)
    three = temporal_gradient_signature(np.array([100.0, 1.0, np.e**2]))
    assert three.slope == pytest.approx(2.0, abs=1e-12)
    assert (three.num_terms, three.window_start, three.window_end) == (1, 3, 3)


def test_floor_and_forced_vanishing() -> None:
    assert MIN_GRADIENT_FLOOR == 1e-12
    # T = 10, K = 5, window = steps 6 to 10 (indices 5 to 9).
    norms = np.ones(10)
    norms[[0, 4]] = 0.0  # outside the window: not counted
    norms[[5, 7]] = 0.0  # inside: 2 floored, and 2 * 2 < 5
    below = temporal_gradient_signature(norms)
    assert below.num_floored == 2
    # Not forced: the regime follows the slope. Hand computation with
    # y = log(1e-12) = L at t = 6 and 8, 0 elsewhere; centred t = -2..2:
    # slope = sum(tc * y) / sum(tc^2) = (-2 L + 0 L) / 10 = -L / 5 > 0.05.
    assert below.slope == pytest.approx(-np.log(1e-12) / 5, rel=1e-12)
    assert below.regime == "exploding"
    # 3 floored in the window: 2 * 3 >= 5, the regime is forced to vanishing.
    norms[6] = 0.0
    forced = temporal_gradient_signature(norms)
    assert forced.num_floored == 3
    assert forced.regime == "vanishing" and forced.alert is True
    # Whole window under the floor: flat slope, regime still vanishing.
    flat = temporal_gradient_signature(np.zeros(10))
    assert flat.num_floored == 5 and flat.slope == 0.0 and flat.regime == "vanishing"


def test_custom_floor() -> None:
    norms = np.full(10, 1e-8)
    assert temporal_gradient_signature(norms).num_floored == 0
    assert temporal_gradient_signature(norms, gradient_floor=1e-6).num_floored == 5


def test_alert_is_strict_at_the_threshold() -> None:
    # Constant slope equal to tau: |slope| > tau is false, up to rounding. The
    # trace is built so that log g(t) is exactly representable: g(t) = 2^t has
    # a slope of log 2, used here as the threshold.
    norms = 2.0 ** np.arange(1, 21)
    exact = temporal_gradient_signature(norms, tau_tgs=np.log(2.0) * (1 + 1e-12))
    assert exact.regime == "stable" and exact.alert is False
    above = temporal_gradient_signature(norms, tau_tgs=np.log(2.0) * (1 - 1e-12))
    assert above.regime == "exploding" and above.alert is True


def test_signature_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least 2 time steps"):
        temporal_gradient_signature(np.array([1.0]))
    with pytest.raises(ValueError, match="at least 2 time steps"):
        temporal_gradient_signature(np.zeros(0))
    with pytest.raises(ValueError, match="one-dimensional"):
        temporal_gradient_signature(np.ones((5, 5)))
    with pytest.raises(ValueError, match="tau_tgs"):
        temporal_gradient_signature(np.ones(10), tau_tgs=0.0)
    with pytest.raises(ValueError, match="gradient_floor"):
        temporal_gradient_signature(np.ones(10), gradient_floor=-1e-10)
    for bad in (np.nan, np.inf, -1.0):
        norms = np.ones(10)
        norms[7] = bad
        with pytest.raises(ValueError, match="finite and non-negative"):
            temporal_gradient_signature(norms)


def test_inputs_are_not_modified() -> None:
    spikes = _counted_spikes()
    norms = np.zeros(10)
    before_spikes, before_norms = spikes.copy(), norms.copy()
    dead_neuron_ratio(spikes)
    layer_sparsity(spikes)
    temporal_gradient_signature(norms)
    assert (spikes == before_spikes).all() and (norms == before_norms).all()


# ---------------------------------------------------------------------------
# Agreement with neurovis3d
# ---------------------------------------------------------------------------

# Written by tests/fixtures/train_reference/make_reference.py, which runs the
# functions of neurovis3d on seeded inputs. This is a check of the port, not an
# oracle: it shows that the two codes agree, not that either is right.
REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "train_reference" / "reference.json").read_text(
        encoding="utf-8"
    )
)


def test_reference_covers_every_regime() -> None:
    cases = REFERENCE["norm_cases"]
    assert {c["regime"] for c in cases} == {"stable", "exploding", "vanishing"}
    forced = [c for c in cases if 2 * c["num_floored"] >= c["num_terms"]]
    partly_floored = [c for c in cases if 0 < 2 * c["num_floored"] < c["num_terms"]]
    assert forced and partly_floored
    assert {len(c["norms"]) for c in cases} == {2, 3, 10, 40, 51}


@pytest.mark.parametrize("case", REFERENCE["spike_cases"])
def test_dead_neuron_ratio_agrees_with_neurovis3d(case: dict) -> None:
    # One trial: the regime in which neurovis3d does not merge samples.
    spikes = np.array(case["spikes"], dtype=np.uint8)[np.newaxis]
    for tau, expected in case["dnr"].items():
        assert dead_mask(spikes, tau_dead=float(tau)).astype(int).tolist() == expected["dead_mask"]
        assert dead_neuron_ratio(spikes, tau_dead=float(tau)) == expected["ratio"]


@pytest.mark.parametrize("case", REFERENCE["spike_cases"])
def test_layer_sparsity_agrees_with_neurovis3d(case: dict) -> None:
    spikes = np.array(case["spikes"], dtype=np.uint8)[np.newaxis]
    trace = layer_sparsity(spikes)[0]
    assert trace.tolist() == case["sparsity_trace"]
    window, alert_window = REFERENCE["sparsity_window"], REFERENCE["alert_window"]
    for tau, expected in case["layer"].items():
        assert trace[-1] == expected["instant"]
        # neurovis3d sums Python floats one by one; NumPy sums pairwise.
        assert sparsity_rolling_mean(trace, window=window) == pytest.approx(
            expected["rolling_avg"], rel=1e-12
        )
        alert = saturation_alert(trace, tau_sat=float(tau), alert_window=alert_window)
        assert alert is expected["alert"]


@pytest.mark.parametrize("case", REFERENCE["norm_cases"])
def test_gradient_signature_agrees_with_neurovis3d(case: dict) -> None:
    result = temporal_gradient_signature(np.array(case["norms"], dtype=np.float64))
    assert result.slope == pytest.approx(case["slope"], rel=1e-9, abs=1e-12)
    for field in ("num_terms", "window_start", "window_end", "regime", "alert", "num_floored"):
        assert getattr(result, field) == case[field], field
