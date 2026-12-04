"""Oracle tests: derived quantities on cases whose answer is known by construction."""

from __future__ import annotations

import numpy as np
import pytest

from neurovisnn.modules.circuit.derive import drive_proxy, population_rate


def test_rate_matches_a_hand_count() -> None:
    # 2 trials, 20 steps of 1 ms, 5 units. Bin of 10 ms -> 2 bins.
    spikes = np.zeros((2, 20, 5), dtype=np.uint8)
    spikes[0, 0, 0] = spikes[0, 3, 1] = spikes[1, 9, 4] = 1  # 3 spikes in the first bin
    spikes[1, 10:20, 2] = 1  # 10 spikes in the second bin
    rate = population_rate(spikes, dt_ms=1.0, bin_ms=10.0)
    # spikes / (trials * units * bin duration in s) = n / (2 * 5 * 0.010) = n * 10
    assert rate.tolist() == pytest.approx([30.0, 100.0])


def test_every_unit_spiking_at_every_step_gives_the_maximum_rate() -> None:
    spikes = np.ones((3, 40, 7), dtype=np.uint8)
    rate = population_rate(spikes, dt_ms=0.5, bin_ms=5.0)
    assert rate.shape == (4,)
    assert rate == pytest.approx(2000.0)  # one spike per 0.5 ms


def test_silence_gives_zero() -> None:
    assert population_rate(np.zeros((1, 10, 3)), 1.0, 5.0).tolist() == [0.0, 0.0]


def test_steps_that_do_not_fill_a_bin_are_dropped() -> None:
    spikes = np.ones((1, 25, 1), dtype=np.uint8)
    assert population_rate(spikes, 1.0, 10.0).shape == (2,)


def test_bin_must_be_a_whole_number_of_steps() -> None:
    with pytest.raises(ValueError, match="whole number of steps"):
        population_rate(np.zeros((1, 10, 1)), dt_ms=1.0, bin_ms=2.5)


def test_wrong_shape_and_too_short_recordings_are_refused() -> None:
    with pytest.raises(ValueError, match="expected"):
        population_rate(np.zeros((10, 3)), 1.0, 5.0)
    with pytest.raises(ValueError, match="shorter than one bin"):
        population_rate(np.zeros((1, 3, 1)), 1.0, 5.0)


def test_drive_proxy_is_rate_times_size_times_weight() -> None:
    drive = drive_proxy(np.array([0.0, 10.0, 20.0]), n_pre=4, mean_abs_weight=0.5)
    assert drive.tolist() == [0.0, 20.0, 40.0]
    with pytest.raises(ValueError):
        drive_proxy(np.array([1.0]), n_pre=0, mean_abs_weight=1.0)
