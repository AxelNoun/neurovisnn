"""Several conditions of one experiment, shown side by side (narratives R2 and R3).

A :class:`~neurovisnn.core.model.Design` labels every trial with a condition.
The functions here say which conditions a scene shows and in which order,
split a recording into one recording per condition, and put the timelines of
the conditions on one scale.

One scale is the point of the picture: each panel is divided by the same
numbers, so that a fuller node in one panel means a higher rate than in the
other. Scaling each condition on its own maximum would make two different
rates look the same.

What the picture is: the mean over the trials of each condition, drawn next
to each other. It is a description. It holds no test, and a visible difference
between two panels says nothing about what a new set of trials would give.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from neurovisnn.core.model import Design, Network, Recording
from neurovisnn.core.scene import CONDITIONS_SHOWN, R3_ROLES, Scene
from neurovisnn.core.timeline import ProjectionKey, Timeline
from neurovisnn.core.vocab import Normalisation

__all__ = [
    "condition_network",
    "condition_order",
    "factor_lines",
    "roles",
    "shared_scale",
    "split_recording",
    "trial_rates",
    "trials_of",
]

Scaled = tuple[dict[str, np.ndarray], dict[ProjectionKey, np.ndarray]]


def trials_of(design: Design, condition: str) -> list[int]:
    """Indices of the trials that carry this condition, in order."""
    return [i for i, label in enumerate(design.conditions) if label == condition]


def condition_network(network: Network, design: Design, condition: str) -> Network:
    """The network as it is in one condition, after ``Design.weight_factors``.

    A projection whose factor is 0 is cut: it is absent, and so is what
    modulates it. Any other factor scales its mean weight. Raises
    ``ValueError`` when a factor names no projection.
    """
    factors = design.weight_factors.get(condition, {})
    known = {proj.key for proj in network.projections if proj.nature != "modulatory"}
    unknown = [key for key in factors if key not in known]
    if unknown:
        raise ValueError(
            f"weight_factors of condition '{condition}' name projections that the network "
            f"does not have: {['->'.join(key) for key in unknown]}"
        )
    kept = []
    for proj in network.projections:
        if proj.nature == "modulatory":
            if factors.get(tuple(proj.modulates), 1.0) > 0:
                kept.append(proj)
            continue
        factor = factors.get(proj.key, 1.0)
        if factor == 0:
            continue
        if factor != 1:
            proj = replace(proj, weight=(1.0 if proj.weight is None else proj.weight) * factor)
        kept.append(proj)
    return Network(network.populations, kept, network.name)


def factor_lines(network: Network, design: Design, condition: str) -> list[str]:
    """What a condition does to the weights, as written above its panel.

    Two lines at most, the room there is; ``numbers.json`` holds all of them.
    """
    changed = [
        f"{network.populations[source].name} \u2192 {network.populations[target].name}: "
        + ("cut" if factor == 0 else f"w \u00d7 {factor:.2f}")
        for (source, target), factor in design.weight_factors.get(condition, {}).items()
        if factor != 1
    ]
    return changed if len(changed) <= 2 else [changed[0], f"and {len(changed) - 1} more changes"]


def condition_order(scene: Scene, design: Design) -> list[str]:
    """The conditions a scene shows, in the order of the panels.

    ``Scene.conditions`` decides when it is set. Without it, R2 takes the two
    conditions of the design, the reference first if the design names one,
    else in the order in which they first label a trial. R3 always needs
    ``Scene.conditions``: which condition is the perturbation and which is the
    rescue cannot be guessed.

    Raises ``ValueError`` with everything that is wrong.
    """
    wanted = CONDITIONS_SHOWN.get(scene.narrative)
    if wanted is None:
        raise ValueError(
            f"narrative '{scene.narrative}' shows no conditions side by side; "
            f"use one of {sorted(CONDITIONS_SHOWN)}"
        )
    present = list(dict.fromkeys(design.conditions))
    if not present:
        raise ValueError(
            f"narrative '{scene.narrative}' needs the condition of each trial: "
            "set Design.conditions, one label per trial"
        )
    problems: list[str] = []
    names = list(scene.conditions)
    if not names:
        if scene.narrative == "R3":
            problems.append(
                "R3 needs conditions = [reference, perturbation, rescue] in the scene; "
                f"the design has {present}"
            )
        elif len(present) != wanted:
            problems.append(
                f"the design has {len(present)} conditions ({present}) and R2 shows two: "
                "name them in the scene, conditions = [first, second]"
            )
        else:
            first = design.reference or scene.reference_condition
            names = sorted(present, key=lambda n: n != first) if first in present else present
    for name in names:
        if name not in present:
            problems.append(f"condition '{name}' labels no trial; the design has {present}")
    if len(names) != wanted and not problems:
        problems.append(f"narrative '{scene.narrative}' shows {wanted} conditions, got {names}")
    for source, reference in (("design", design.reference), ("scene", scene.reference_condition)):
        if names and reference is not None and reference != names[0]:
            problems.append(
                f"the {source} names '{reference}' as the reference, but the first panel is "
                f"'{names[0]}': the reference comes first"
            )
    if problems:
        raise ValueError(
            "cannot show the conditions side by side:\n" + "\n".join(f"  - {p}" for p in problems)
        )
    return names


def roles(scene: Scene, design: Design, names: list[str]) -> list[str | None]:
    """What each panel is: the three roles of R3; for R2, the reference if one is named."""
    if scene.narrative == "R3":
        return list(R3_ROLES)
    reference = design.reference or scene.reference_condition
    return ["reference" if name == reference else None for name in names]


def split_recording(recording: Recording, design: Design, names: list[str]) -> dict[str, Recording]:
    """One recording per condition, holding the trials of that condition only."""
    out: dict[str, Recording] = {}
    for name in names:
        trials = trials_of(design, name)
        if not trials:
            raise ValueError(f"condition '{name}' labels no trial")
        out[name] = Recording(
            dt_ms=recording.dt_ms,
            spikes={pid: spikes[trials] for pid, spikes in recording.spikes.items()},
            spike_phase=recording.spike_phase,
        )
    return out


def trial_rates(spikes: np.ndarray, dt_ms: float, bin_ms: float) -> np.ndarray:
    """Firing rate of a population in each trial and each bin, in Hz.

    ``spikes`` has shape ``(n_trials, n_steps, n_units)``; the result has shape
    ``(n_trials, n_bins)``. The mean over the trials is the rate of the
    population as the pictures show it: every trial has the same number of
    units and of time steps, so the mean of the rates is the rate of the pool.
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
    counts = used.reshape(n_trials, n_bins, steps_per_bin, n_units).sum(axis=(2, 3))
    return counts / (n_units * bin_ms / 1000.0)


def shared_scale(
    timelines: dict[str, Timeline], mode: Normalisation = "global"
) -> tuple[dict[str, Scaled], dict[str, float]]:
    """Scale the rates and drives of several conditions to [0, 1] with common divisors.

    ``global``: one divisor for all populations and all conditions (resp. all
    projections), the largest value anywhere. ``local``: one divisor per
    population (resp. projection), its largest value over all conditions; the
    levels of one population are then comparable between conditions, not
    between populations.

    Returns, for each condition, the scaled rates and drives, and the divisors.
    """

    def divisors(series_of: dict[str, dict], prefix: str) -> tuple[dict, dict[str, float]]:
        keys = list(dict.fromkeys(key for series in series_of.values() for key in series))
        top = {
            key: max(float(np.max(series[key])) for series in series_of.values() if key in series)
            for key in keys
        }
        if mode == "global":
            overall = max(top.values(), default=0.0)
            top = dict.fromkeys(keys, overall)
        top = {key: value or 1.0 for key, value in top.items()}
        named = {
            f"{prefix}:{key if isinstance(key, str) else '->'.join(key)}": value
            for key, value in top.items()
        }
        return top, named

    rate_top, rate_norms = divisors({c: t.rates_hz for c, t in timelines.items()}, "rate_hz")
    drive_top, drive_norms = divisors({c: t.drives for c, t in timelines.items()}, "drive")
    scaled: dict[str, Scaled] = {}
    for condition, timeline in timelines.items():
        scaled[condition] = (
            {k: np.asarray(v, dtype=float) / rate_top[k] for k, v in timeline.rates_hz.items()},
            {k: np.asarray(v, dtype=float) / drive_top[k] for k, v in timeline.drives.items()},
        )
    return scaled, {**rate_norms, **drive_norms}
