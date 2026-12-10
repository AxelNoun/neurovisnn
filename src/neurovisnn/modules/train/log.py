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

A log is exchanged as a JSON file, so that a training script can write it
without Neurovisnn and without NumPy (see :func:`save_training_log`)::

    {"format": "neurovisnn-training-log", "version": 1,
     "dt_ms": 0.5, "evaluated_on": "816 validation recordings",
     "epochs": [1, 2],
     "scalars": {"validation": [0.10, 0.20]},
     "spike_fraction": {"hidden": [[0.0, 0.01], [0.0, 0.02]]}}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from neurovisnn.modules.train.indicators import DEFAULT_TAU_DEAD

LOG_FORMAT = "neurovisnn-training-log"
LOG_VERSION = 1

__all__ = [
    "TrainingLog",
    "TrainingLogError",
    "check_series_against_log",
    "dead_neuron_ratio_by_epoch",
    "load_training_log",
    "mean_rate_hz_by_epoch",
    "save_training_log",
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


def save_training_log(log: TrainingLog, path: str | Path) -> Path:
    """Write a valid log as a JSON file and return its path.

    Numbers are written with the full precision of a Python float: a log read
    back gives the same series.
    """
    log.validate()
    content = {
        "format": LOG_FORMAT,
        "version": LOG_VERSION,
        "dt_ms": float(log.dt_ms),
        "evaluated_on": log.evaluated_on,
        "epochs": [int(e) for e in log.epochs],
        "scalars": {k: np.asarray(v, dtype=float).tolist() for k, v in log.scalars.items()},
        "spike_fraction": {
            k: np.asarray(v, dtype=float).tolist() for k, v in log.spike_fraction.items()
        },
    }
    path = Path(path)
    path.write_text(json.dumps(content) + "\n", encoding="utf-8")
    return path


def load_training_log(path: str | Path) -> TrainingLog:
    """Read a log written by :func:`save_training_log`, or by hand in the same format.

    Raises :class:`TrainingLogError`, with everything that is wrong, when the
    file is not a valid log.
    """
    path = Path(path)
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TrainingLogError(f"{path} is not a JSON file: {exc}") from exc
    if not isinstance(content, dict) or content.get("format") != LOG_FORMAT:
        raise TrainingLogError(
            f'{path} is not a training log: it must be a JSON object with "format": "{LOG_FORMAT}"'
        )
    if content.get("version") != LOG_VERSION:
        raise TrainingLogError(
            f"{path} has version {content.get('version')!r}; this Neurovisnn reads version "
            f"{LOG_VERSION}"
        )
    known = {"format", "version", "dt_ms", "evaluated_on", "epochs", "scalars", "spike_fraction"}
    problems = [f"unknown key '{key}'" for key in sorted(set(content) - known)]
    problems += [f"missing key '{key}'" for key in ("dt_ms", "epochs") if key not in content]
    for key in ("scalars", "spike_fraction"):
        if not isinstance(content.get(key, {}), dict):
            problems.append(f"'{key}' must be an object that maps a name to a list")
    if not isinstance(content.get("dt_ms", 1.0), (int, float)) or isinstance(
        content.get("dt_ms"), bool
    ):
        problems.append(f"'dt_ms' must be a number, got {content.get('dt_ms')!r}")
    if problems:
        raise TrainingLogError(
            f"{path} is not a valid training log:\n" + "\n".join(f"  - {p}" for p in problems)
        )
    try:
        log = TrainingLog(
            epochs=np.asarray(content["epochs"]),
            dt_ms=float(content["dt_ms"]),
            spike_fraction={
                k: np.asarray(v, dtype=float) for k, v in content.get("spike_fraction", {}).items()
            },
            scalars={k: np.asarray(v, dtype=float) for k, v in content.get("scalars", {}).items()},
            evaluated_on=str(content.get("evaluated_on", "")),
        )
    except (TypeError, ValueError) as exc:
        # A ragged list or a text where a number is expected.
        raise TrainingLogError(f"{path}: a list of numbers could not be read: {exc}") from exc
    return log.validate()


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
