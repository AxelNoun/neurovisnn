"""Derived quantities of the ``circuit`` module. Pure functions, no state."""

from __future__ import annotations

import numpy as np

__all__ = ["drive_proxy", "population_rate"]


def population_rate(spikes: np.ndarray, dt_ms: float, bin_ms: float) -> np.ndarray:
    """Firing rate of a population in consecutive bins, in Hz.

    ``spikes`` has shape ``(n_trials, n_steps, n_units)``. The rate of a bin is
    the number of spikes in it divided by (trials x units x bin duration). The
    bin must be a whole number of time steps; steps left over at the end, too
    few to fill a bin, are dropped.
    """
    if spikes.ndim != 3:
        raise ValueError(f"expected (trials, steps, units), got shape {spikes.shape}")
    steps_per_bin = round(bin_ms / dt_ms)
    if steps_per_bin < 1 or abs(steps_per_bin * dt_ms - bin_ms) > 1e-9:
        raise ValueError(f"bin_ms={bin_ms} is not a whole number of steps of dt_ms={dt_ms}")
    n_trials, n_steps, n_units = spikes.shape
    n_bins = n_steps // steps_per_bin
    if n_bins == 0:
        raise ValueError("the recording is shorter than one bin")
    used = spikes[:, : n_bins * steps_per_bin, :]
    counts = used.reshape(n_trials, n_bins, steps_per_bin, n_units).sum(axis=(0, 2, 3))
    return counts / (n_trials * n_units * bin_ms / 1000.0)


def drive_proxy(rate_pre_hz: np.ndarray, n_pre: int, mean_abs_weight: float) -> np.ndarray:
    """First-order proxy of what a projection delivers.

    This is presynaptic rate x number of presynaptic units x mean absolute
    weight. It ignores synaptic filtering, connection probability, short-term
    plasticity and any modulation. It orders projections by strength for
    drawing; it is NOT a synaptic current and must not be reported as one.
    """
    if n_pre < 1 or mean_abs_weight < 0:
        raise ValueError("n_pre must be >= 1 and mean_abs_weight >= 0")
    return np.asarray(rate_pre_hz, dtype=float) * n_pre * mean_abs_weight
