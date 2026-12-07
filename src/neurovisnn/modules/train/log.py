"""A training run seen epoch by epoch, and what the ``train`` module derives from it.

A :class:`TrainingLog` holds what a training script measured at the end of each
epoch on an evaluation set: scalars (accuracies, loss) and, for each recorded
population, the spike fraction of every unit, as defined by
:func:`neurovisnn.modules.train.indicators.spike_fraction`.

From the spike fractions this file derives one value per epoch:

* the dead neuron ratio, with the definition of ``indicators.dead_neuron_ratio``
  (spike fraction strictly below ``tau_dead``);
* the share of silent units (spike fraction equal to zero), which does not
  depend on a threshold;
* the mean firing rate of the population, in hertz.

Layer sparsity and the temporal gradient signature need the spikes of every
time step and the gradient norms: a log of spike fractions does not hold them,
and nothing here estimates them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neurovisnn.modules.train.indicators import DEFAULT_TAU_DEAD

__all__ = [
    "TrainingLog",
    "TrainingLogError",
    "check_series_against_log",
    "dead_neuron_ratio_by_epoch",
    "mean_rate_hz_by_epoch",
    "silent_unit_ratio_by_epoch",
]


class TrainingLogError(ValueError):
    """Raised when a training log is not valid."""


@dataclass
class TrainingLog:
    """Measurements taken once per epoch.

    ``spike_fraction`` maps a population id to an array of shape
    ``(n_epochs, n_units)``: the share of the time steps of the evaluation set
    in which each unit spikes, in [0, 1]. ``scalars`` maps a name to one value
    per epoch. ``evaluated_on`` says in words what the evaluation set is; it is
    printed on the rendering.
    """

    epochs: np.ndarray
    dt_ms: float
    spike_fraction: dict[str, np.ndarray] = field(default_factory=dict)
    scalars: dict[str, np.ndarray] = field(default_factory=dict)
    evaluated_on: str = ""

    @property
    def n_epochs(self) -> int:
        return len(self.epochs)

    def problems(self) -> list[str]:
        out: list[str] = []
        epochs = np.asarray(self.epochs)
        if epochs.ndim != 1 or len(epochs) == 0:
            return ["the log holds no epoch: give at least one"]
        if not np.issubdtype(epochs.dtype, np.integer):
            out.append("epoch numbers must be integers")
        elif (np.diff(epochs) <= 0).any():
            out.append("epoch numbers must be strictly increasing")
        if not self.dt_ms > 0:
            out.append(f"dt_ms must be > 0, got {self.dt_ms!r}")
        for name, values in self.scalars.items():
            arr = np.asarray(values, dtype=float)
            if arr.shape != (len(epochs),):
                out.append(
                    f"scalar '{name}' has shape {arr.shape}, expected one value per epoch "
                    f"({len(epochs)},)"
                )
            elif not np.isfinite(arr).all():
                out.append(f"scalar '{name}' holds a value that is not finite")
        for pid, values in self.spike_fraction.items():
            arr = np.asarray(values, dtype=float)
            if arr.ndim != 2 or arr.shape[0] != len(epochs):
                out.append(
                    f"spike fractions of '{pid}' have shape {arr.shape}, expected "
                    f"({len(epochs)}, n_units)"
                )
            elif arr.shape[1] == 0:
                out.append(f"population '{pid}' has no unit")
            elif not np.isfinite(arr).all() or (arr < 0).any() or (arr > 1).any():
                out.append(f"spike fractions of '{pid}' must be in [0, 1]")
        return out

    def validate(self) -> TrainingLog:
        problems = self.problems()
        if problems:
            raise TrainingLogError(
                "training log is not valid:\n" + "\n".join(f"  - {p}" for p in problems)
            )
        return self


def _fractions(spike_fraction: np.ndarray) -> np.ndarray:
    arr = np.asarray(spike_fraction, dtype=float)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"expected (epochs, units) with at least one unit, got shape {arr.shape}")
    return arr


def dead_neuron_ratio_by_epoch(
    spike_fraction: np.ndarray, *, tau_dead: float = DEFAULT_TAU_DEAD
) -> np.ndarray:
    """Dead neuron ratio of each epoch; shape ``(n_epochs,)``, values in [0, 1].

    Same definition as ``indicators.dead_neuron_ratio``: the share of units
    whose spike fraction is strictly below ``tau_dead``.
    """
    if not 0.0 <= tau_dead <= 1.0:
        raise ValueError(f"tau_dead must be in [0, 1], got {tau_dead}")
    return (_fractions(spike_fraction) < tau_dead).mean(axis=1)


def silent_unit_ratio_by_epoch(spike_fraction: np.ndarray) -> np.ndarray:
    """Share of units without a single spike on the evaluation set, epoch by epoch."""
    return (_fractions(spike_fraction) == 0).mean(axis=1)


def mean_rate_hz_by_epoch(spike_fraction: np.ndarray, dt_ms: float) -> np.ndarray:
    """Mean firing rate of the population at each epoch, in hertz.

    A spike fraction is a number of spikes per time step, so the rate is the
    fraction divided by the duration of a step. This holds when a unit spikes
    at most once per step, which is what a spike fraction counts.
    """
    if not dt_ms > 0:
        raise ValueError(f"dt_ms must be > 0, got {dt_ms}")
    return _fractions(spike_fraction).mean(axis=1) * 1000.0 / dt_ms


def check_series_against_log(
    log: TrainingLog,
    population: str,
    *,
    dead: np.ndarray,
    silent: np.ndarray,
    rate_hz: np.ndarray,
    tau_dead: float = DEFAULT_TAU_DEAD,
    tolerance: float = 1e-9,
) -> list[str]:
    """Recount the three series from the spike fractions, with plain loops.

    The loops are written here on purpose: the recount must not share code with
    the vectorised functions above. Returns the list of disagreements; an empty
    list means the audit passes.
    """
    problems: list[str] = []
    fractions = log.spike_fraction[population]
    for e, row in enumerate(fractions):
        n_dead = n_silent = 0
        total = 0.0
        for value in row:
            if value < tau_dead:
                n_dead += 1
            if value == 0:
                n_silent += 1
            total += float(value)
        n_units = len(row)
        expected = {
            "dead neuron ratio": (n_dead / n_units, dead),
            "silent unit ratio": (n_silent / n_units, silent),
            "mean rate (Hz)": (total / n_units * 1000.0 / log.dt_ms, rate_hz),
        }
        for name, (counted, shown) in expected.items():
            if abs(counted - float(shown[e])) > tolerance * max(1.0, abs(counted)):
                problems.append(
                    f"population '{population}', epoch {int(log.epochs[e])}, {name}: "
                    f"shown {float(shown[e]):.6f}, counted {counted:.6f}"
                )
                return problems
    return problems
