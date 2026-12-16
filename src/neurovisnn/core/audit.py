"""Checks that what is shown matches the data, and a record of how it was made.

Two rules of the project live here:

* every number on screen is recomputed from the data by a second, independent
  path, and the two must agree;
* every output carries its provenance: versions, parameters and hashes.
"""

from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path

import numpy as np

from neurovisnn import __version__
from neurovisnn.core.model import Design, Network, Recording
from neurovisnn.core.timeline import Timeline

__all__ = [
    "check_conditions_against_design",
    "check_inputs_against_spikes",
    "check_rates_against_counts",
    "provenance",
    "sha256_file",
]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance(**fields: object) -> dict[str, object]:
    """Versions and platform, plus whatever the caller records."""
    return {
        "neurovisnn": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        **fields,
    }


def check_rates_against_counts(
    recording: Recording, timeline: Timeline, *, tolerance_hz: float = 1e-9
) -> list[str]:
    """Compare the rates of a timeline with direct spike counts.

    The count is done here with plain loops on purpose: it must not share code
    with the vectorised function that produced the timeline. Returns the list of
    disagreements; an empty list means the audit passes.
    """
    problems: list[str] = []
    steps_per_bin = round(timeline.step_ms / recording.dt_ms)
    if steps_per_bin < 1 or abs(steps_per_bin * recording.dt_ms - timeline.step_ms) > 1e-9:
        return [
            f"timeline step {timeline.step_ms} ms is not a whole number of "
            f"recording steps of {recording.dt_ms} ms"
        ]
    for pid, spikes in recording.spikes.items():
        shown = timeline.rates_hz.get(pid)
        if shown is None:
            problems.append(f"population '{pid}' has spikes but no rate in the timeline")
            continue
        n_trials, _, n_units = spikes.shape
        for b, value in enumerate(shown):
            count = 0
            for step in range(b * steps_per_bin, (b + 1) * steps_per_bin):
                count += int(spikes[:, step, :].sum())
            expected = count / (n_trials * n_units * timeline.step_ms / 1000.0)
            if abs(expected - float(value)) > tolerance_hz:
                problems.append(
                    f"population '{pid}', bin {b}: shown {float(value):.6f} Hz, "
                    f"counted {expected:.6f} Hz"
                )
                break
    return problems


def check_inputs_against_spikes(
    network: Network, recording: Recording, timeline: Timeline, *, tolerance: float = 1e-9
) -> list[str]:
    """Compare the synaptic inputs of a timeline with a sum over the spikes.

    Each step with spikes adds its own exponential, integrated over each bin in
    closed form; the function that produced the timeline runs a recursion over the
    steps instead. ``tolerance`` is relative to the largest input of the projection.
    A timeline of drive proxies has nothing to check here.
    """
    if timeline.drive_quantity != "synaptic_input":
        return []
    problems: list[str] = []
    edges = np.arange(timeline.n_steps + 1) * timeline.step_ms
    for proj in network.projections:
        spikes = recording.spikes.get(proj.source)
        if proj.nature == "modulatory" or spikes is None:
            continue
        shown = timeline.drives.get(proj.key)
        if shown is None or proj.synapse is None or proj.weight is None:
            problems.append(f"projection {'->'.join(proj.key)}: no synaptic input to check")
            continue
        tau = proj.synapse.tau_ms
        expected = np.zeros(timeline.n_steps)
        for step in range(recording.n_steps):
            count = int(spikes[:, step, :].sum())
            if count:
                spike_ms = (step + recording.spike_phase) * recording.dt_ms
                since = np.maximum(edges - spike_ms - proj.synapse.delay_ms, 0.0)
                expected += count * np.diff(-np.expm1(-since / tau)) * tau
        expected *= proj.weight / (recording.n_trials * timeline.step_ms)
        gap = np.abs(expected - np.asarray(shown, dtype=float))
        worst = int(np.argmax(gap))
        if not gap[worst] <= tolerance * max(float(expected.max()), 1e-300):
            problems.append(
                f"projection {'->'.join(proj.key)}, bin {worst}: shown "
                f"{float(shown[worst]):.6g}, recomputed {expected[worst]:.6g}"
            )
    return problems


def check_conditions_against_design(
    recording: Recording, design: Design, parts: dict[str, Recording]
) -> list[str]:
    """Check that each condition holds exactly its own trials.

    Walks the trials one by one, without the function that made ``parts``: the
    k-th trial labelled with a condition must be the k-th trial of the
    recording of that condition, spike for spike. Returns the disagreements.
    """
    problems: list[str] = []
    seen = dict.fromkeys(parts, 0)
    for trial, label in enumerate(design.conditions):
        if label not in parts:
            continue
        k = seen[label]
        seen[label] = k + 1
        for pid, spikes in recording.spikes.items():
            part = parts[label].spikes.get(pid)
            if part is None or k >= part.shape[0] or not np.array_equal(part[k], spikes[trial]):
                problems.append(
                    f"condition '{label}': trial {trial} of the recording is not trial {k} of "
                    f"the condition for population '{pid}'"
                )
                return problems
    for label, part in parts.items():
        if part.n_trials != seen[label]:
            problems.append(
                f"condition '{label}': {part.n_trials} trials shown, {seen[label]} trials "
                "carry this label"
            )
    return problems
