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
from neurovisnn.core.model import Recording
from neurovisnn.core.timeline import Timeline

__all__ = ["check_rates_against_counts", "provenance", "sha256_file"]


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
