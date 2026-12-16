"""Derived quantities of the ``circuit`` module. Pure functions, no state."""

from __future__ import annotations

import numpy as np

__all__ = ["drive_proxy", "population_rate", "synaptic_input"]


def _bins(spikes: np.ndarray, dt_ms: float, bin_ms: float) -> tuple[int, int]:
    """Steps per bin and number of whole bins."""
    if spikes.ndim != 3:
        raise ValueError(f"expected (trials, steps, units), got shape {spikes.shape}")
    steps_per_bin = round(bin_ms / dt_ms)
    if steps_per_bin < 1 or abs(steps_per_bin * dt_ms - bin_ms) > 1e-9:
        raise ValueError(f"bin_ms={bin_ms} is not a whole number of steps of dt_ms={dt_ms}")
    n_bins = spikes.shape[1] // steps_per_bin
    if n_bins == 0:
        raise ValueError("the recording is shorter than one bin")
    return steps_per_bin, n_bins


def population_rate(spikes: np.ndarray, dt_ms: float, bin_ms: float) -> np.ndarray:
    """Firing rate of a population in consecutive bins, in Hz.

    ``spikes`` has shape ``(n_trials, n_steps, n_units)``. The rate of a bin is
    the number of spikes in it divided by (trials x units x bin duration). The
    bin must be a whole number of time steps; steps left over at the end, too
    few to fill a bin, are dropped.
    """
    steps_per_bin, n_bins = _bins(spikes, dt_ms, bin_ms)
    n_trials, _, n_units = spikes.shape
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


def synaptic_input(
    spikes_pre: np.ndarray,
    dt_ms: float,
    bin_ms: float,
    *,
    mean_abs_weight: float,
    tau_ms: float,
    delay_ms: float = 0.0,
    spike_phase: float = 1.0,
) -> np.ndarray:
    """Magnitude of the input one target cell receives, in the unit of the weight.

    Mean over the target cells, over the trials and over the time of each bin, for
    exponential synapses: a spike adds the weight after ``delay_ms``, and the input decays
    with ``tau_ms``. ``mean_abs_weight`` is the mean over all pairs of cells, zero for a
    pair that is not connected. ``spike_phase`` places a spike in its time step, from 0
    (start) to 1 (end); see :class:`~neurovisnn.core.model.Recording`.

    As in Rotter and Diesmann (1999), doi:10.1007/s004220050570, the decay over a step is
    applied as an exact factor, not as a numerical scheme.

    The time average is exact, not sampled. What is approximate:

    * every source cell counts for the same mean weight. The result is the true mean
      over the targets when the cells that fire more do not have stronger outputs;
    * one delay stands for all connections;
    * a spike time that was rounded down to the grid is known to one step: with
      ``spike_phase = 0.5`` it is off by half a step at most, and right on average;
    * spikes before the recording are unknown: the input starts from zero and is too
      low during the first ``delay_ms`` plus a few ``tau_ms``.
    """
    if mean_abs_weight < 0 or not tau_ms > 0 or delay_ms < 0 or not 0 <= spike_phase <= 1:
        raise ValueError(
            "mean_abs_weight and delay_ms must be >= 0, tau_ms > 0 and spike_phase in [0, 1]"
        )
    steps_per_bin, n_bins = _bins(spikes_pre, dt_ms, bin_ms)
    n_steps = n_bins * steps_per_bin
    per_trial = spikes_pre[:, :n_steps, :].sum(axis=(0, 2)) / spikes_pre.shape[0]

    # A spike of step n arrives in step n + shift, `late` after the start of that step.
    wait = spike_phase * dt_ms + delay_ms
    shift = int(wait / dt_ms + 1e-9)
    late = max(wait - shift * dt_ms, 0.0)
    arriving = np.zeros(n_steps)
    if shift < n_steps:
        arriving[shift:] = per_trial[: n_steps - shift]

    keep, keep_new = np.exp(-dt_ms / tau_ms), np.exp(-(dt_ms - late) / tau_ms)
    state, charge = 0.0, np.empty(n_steps)
    for n, new in enumerate(arriving):
        charge[n] = tau_ms * (state * (1.0 - keep) + new * (1.0 - keep_new))
        state = state * keep + new * keep_new
    return mean_abs_weight * charge.reshape(n_bins, steps_per_bin).sum(axis=1) / bin_ms
