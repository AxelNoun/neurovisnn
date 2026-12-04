"""Indicators of the ``train`` module. Pure functions, no state, NumPy only.

Ported from the earlier ``neurovis3d`` project (commit ``8a1048f``), whose
charter (``docs/notes/00_CHARTE.md``, sections 7.1 to 7.3) holds the
definitions:

* dead neuron ratio: ``src/neurovis3d/monitor/indicators/dnr.py``;
* layer sparsity: ``src/neurovis3d/monitor/indicators/sparsity.py``;
* temporal gradient signature: ``src/neurovis3d/monitor/indicators/tgs.py``.

Spikes have the shape of the common model, ``(n_trials, n_steps, n_units)``.

Differences with neurovis3d, on purpose (see ``DECISIONS.md``, D026):

* Trials are never merged. neurovis3d reduces a batch with a logical OR, so a
  unit that spikes in one sample counts as active for the whole batch, which
  hides dead units. Here every trial counts on its own; the two agree when
  there is one sample per batch.
* Only the dead neuron ratio over a whole evaluation set is ported. The
  sliding-window variant of neurovis3d depends on the length of the window and
  is not interchangeable with it.
* The threshold of the dead neuron ratio is a fraction of time steps, without
  unit; neurovis3d calls it "normalised Hz".
* A trace of gradient norms that holds a negative, infinite or NaN value is
  refused; neurovis3d would return a NaN slope labelled "stable".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "DEFAULT_ALERT_WINDOW",
    "DEFAULT_SPARSITY_WINDOW",
    "DEFAULT_TAU_DEAD",
    "DEFAULT_TAU_SAT",
    "DEFAULT_TAU_TGS",
    "MIN_GRADIENT_FLOOR",
    "GradientSignature",
    "Regime",
    "dead_mask",
    "dead_neuron_ratio",
    "layer_sparsity",
    "saturation_alert",
    "sparsity_rolling_mean",
    "spike_fraction",
    "temporal_gradient_signature",
]

# Defaults of the neurovis3d charter, sections 7.1, 7.2 and 7.3.
DEFAULT_TAU_DEAD = 0.01  # fraction of time steps with a spike
DEFAULT_SPARSITY_WINDOW = 100  # time steps
DEFAULT_TAU_SAT = 0.50  # sparsity
DEFAULT_ALERT_WINDOW = 500  # time steps
DEFAULT_TAU_TGS = 0.05  # log per time step
MIN_GRADIENT_FLOOR = 1e-12  # same unit as the gradient norm

Regime = Literal["stable", "exploding", "vanishing"]


def _as_spikes(spikes: np.ndarray) -> np.ndarray:
    array = np.asarray(spikes)
    if array.ndim != 3:
        raise ValueError(f"expected (trials, steps, units), got shape {array.shape}")
    return array != 0


# ---------------------------------------------------------------------------
# Dead neuron ratio
# ---------------------------------------------------------------------------


def spike_fraction(spikes: np.ndarray) -> np.ndarray:
    """Fraction of time steps in which each unit spikes, over all trials.

    Returns an array of shape ``(n_units,)`` with values in [0, 1]. A time
    step counts once, whatever the number of spikes it holds.
    """
    active = _as_spikes(spikes)
    n_trials, n_steps, n_units = active.shape
    if n_units == 0:
        raise ValueError("the layer has no unit: a dead neuron ratio is undefined")
    if n_trials * n_steps == 0:
        raise ValueError("the recording has no time step: record at least one trial")
    return active.sum(axis=(0, 1)) / (n_trials * n_steps)


def dead_mask(spikes: np.ndarray, *, tau_dead: float = DEFAULT_TAU_DEAD) -> np.ndarray:
    """Units whose spike fraction is strictly below ``tau_dead``; shape ``(n_units,)``."""
    if not 0.0 <= tau_dead <= 1.0:
        raise ValueError(f"tau_dead must be in [0, 1], got {tau_dead}")
    return spike_fraction(spikes) < tau_dead


def dead_neuron_ratio(spikes: np.ndarray, *, tau_dead: float = DEFAULT_TAU_DEAD) -> float:
    """Fraction of the units of a layer that are dead, in [0, 1].

    ``DNR = |{i : f_i < tau_dead}| / n_units``, where ``f_i`` is the spike
    fraction of unit ``i`` over the whole evaluation set.
    """
    mask = dead_mask(spikes, tau_dead=tau_dead)
    return float(mask.sum() / mask.size)


# ---------------------------------------------------------------------------
# Layer sparsity
# ---------------------------------------------------------------------------


def layer_sparsity(spikes: np.ndarray) -> np.ndarray:
    """Instantaneous sparsity ``1 - n_active / n_units``; shape ``(n_trials, n_steps)``.

    1 means every unit is silent, 0 that every unit spikes. A layer without
    units has a sparsity of 1 at every step, the convention of neurovis3d.
    """
    active = _as_spikes(spikes)
    n_trials, n_steps, n_units = active.shape
    if n_units == 0:
        return np.ones((n_trials, n_steps))
    return 1.0 - active.sum(axis=2) / n_units


def _as_trace(trace: np.ndarray) -> np.ndarray:
    array = np.asarray(trace, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"expected a one-dimensional trace, got shape {array.shape}")
    return array


def sparsity_rolling_mean(trace: np.ndarray, *, window: int = DEFAULT_SPARSITY_WINDOW) -> float:
    """Mean of the last ``window`` values of a sparsity trace (fewer if the trace is shorter)."""
    array = _as_trace(trace)
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if array.size == 0:
        raise ValueError("the sparsity trace is empty")
    return float(array[-window:].mean())


def saturation_alert(
    trace: np.ndarray,
    *,
    tau_sat: float = DEFAULT_TAU_SAT,
    alert_window: int = DEFAULT_ALERT_WINDOW,
) -> bool:
    """True when the mean sparsity of the last ``alert_window`` steps is below ``tau_sat``.

    A trace shorter than ``alert_window`` never raises the alert.
    """
    array = _as_trace(trace)
    if alert_window < 1:
        raise ValueError(f"alert_window must be >= 1, got {alert_window}")
    if array.size < alert_window:
        return False
    return bool(array[-alert_window:].mean() < tau_sat)


# ---------------------------------------------------------------------------
# Temporal gradient signature
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GradientSignature:
    """Temporal gradient signature of one layer.

    ``slope`` is in log per time step: positive when the gradient norm grows
    along forward time (exploding), negative when it decays (vanishing).
    ``window_start`` and ``window_end`` are 1-indexed and inclusive;
    ``num_terms`` is the number of steps of the window and ``num_floored`` the
    number of them that were raised to the floor before the logarithm.
    """

    slope: float
    num_terms: int
    window_start: int
    window_end: int
    regime: Regime
    alert: bool
    num_floored: int


def temporal_gradient_signature(
    norms: np.ndarray,
    *,
    tau_tgs: float = DEFAULT_TAU_TGS,
    gradient_floor: float = MIN_GRADIENT_FLOOR,
) -> GradientSignature:
    """Slope of ``log g(t)`` over the last half of a backward pass.

    ``norms`` holds ``g(t)``, the L2 norm of the gradient of the loss with
    respect to the membrane potential of a layer at each time step, in forward
    order, shape ``(T,)``. The slope is the ordinary least-squares regression
    of ``log g(t)`` on ``t`` over the ``K = max(1, T // 2)`` last steps.

    Values below ``gradient_floor`` are raised to it before the logarithm.
    When at least half of the window is floored (``2 * num_floored >= K``) the
    regime is "vanishing" whatever the slope. Between one floored value and
    that limit the slope is biased and nothing warns: read ``num_floored``.

    With ``T`` of 2 or 3, ``K`` is 1 and no regression is possible: the slope
    is ``log g(T) - log g(T - 1)`` while the window is reported as the single
    step ``T``. This is kept from neurovis3d.
    """
    if tau_tgs <= 0.0:
        raise ValueError(f"tau_tgs must be > 0, got {tau_tgs!r}")
    if gradient_floor <= 0.0:
        raise ValueError(f"gradient_floor must be > 0, got {gradient_floor!r}")
    array = _as_trace(norms)
    n_steps = array.size
    if n_steps < 2:
        raise ValueError(
            f"the trace has {n_steps} time step(s); a slope needs at least 2 time steps"
        )
    if not (np.isfinite(array).all() and (array >= 0).all()):
        raise ValueError(
            "gradient norms must be finite and non-negative; "
            "check the backward pass before computing the signature"
        )

    k = max(1, n_steps // 2)
    below = array < gradient_floor
    log_norms = np.log(np.where(below, gradient_floor, array))

    if k >= 2:
        # Regression on the 1-indexed forward time t = T-K+1 .. T.
        t = np.arange(n_steps - k + 1, n_steps + 1, dtype=np.float64)
        y = log_norms[n_steps - k :]
        centred = t - t.mean()
        slope = float((centred * (y - y.mean())).sum() / (centred * centred).sum())
    else:
        slope = float(log_norms[-1] - log_norms[-2])

    num_floored = int(below[n_steps - k :].sum())
    regime: Regime
    if 2 * num_floored >= k or slope < -tau_tgs:
        regime = "vanishing"
    elif slope > tau_tgs:
        regime = "exploding"
    else:
        regime = "stable"

    return GradientSignature(
        slope=slope,
        num_terms=k,
        window_start=n_steps - k + 1,
        window_end=n_steps,
        regime=regime,
        alert=regime != "stable",
        num_floored=num_floored,
    )
