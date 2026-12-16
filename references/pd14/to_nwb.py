"""Write a simulation of the cortical microcircuit as an NWB file.

Consumes: a ``.npz`` file written by ``simulate.py``.
Produces: the same name with the suffix ``.nwb`` (not committed). Table
``/units``: one row per neuron, silent ones included, with its ``population``
and the interval during which it was recorded. Table ``/intervals/trials``: one
row per window, with its ``condition`` and, for the thalamic condition, the
time of the pulse.
Working hypothesis: none; no spike is added, moved or left out.

``neurovisnn.io.nwb_adapter`` reads the result. Needs ``pip install -e ".[formats]"``.

    python references/pd14/to_nwb.py references/pd14/data/spontaneous_scale1_seed1.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO, NWBFile

#: NWB asks for a date; a simulation has none. A fixed one keeps the content repeatable.
SESSION_START = datetime(2000, 1, 1, tzinfo=UTC)


def to_nwb(source: Path) -> Path:
    with np.load(source) as data:
        info = json.loads(str(data["info"]))
        spikes = {name: (data[f"step:{name}"], data[f"unit:{name}"]) for name in info["sizes"]}
    dt_s = info["resolution_ms"] / 1000.0
    duration_s = info["duration_ms"] / 1000.0
    analysis = info["parameters"]["analysis"]
    scale = info["scale"]
    note = "full scale" if scale == 1.0 else f"REDUCED SCALE {scale:g}, not the published model"
    nwb = NWBFile(
        session_description=f"Simulation of Potjans and Diesmann (2014), {info['condition']}, "
        f"{note}, seed {info['seed']}. The date is a placeholder.",
        identifier=source.stem,
        session_start_time=SESSION_START,
        notes=json.dumps(info),
    )
    nwb.add_unit_column("population", "population of the neuron, as in Table 5 of the article")
    for name, size in info["sizes"].items():
        step, unit = spikes[name]
        if step.size and (step.min() < 0 or step.max() * dt_s >= duration_s or unit.max() >= size):
            raise ValueError(f"population {name}: a spike lies outside the run or the population")
        # Spikes are sorted by neuron, then by time.
        ends = np.searchsorted(unit, np.arange(size), side="right")
        for train in np.split(step, ends[:-1]):
            nwb.add_unit(
                spike_times=train * dt_s, obs_intervals=[[0.0, duration_s]], population=name
            )

    nwb.add_trial_column("condition", "spontaneous activity or brief thalamic stimulation")
    onsets = np.array(info["onsets_ms"]) / 1000.0
    if onsets.size:
        nwb.add_trial_column("onset_time", "start of the thalamic pulse, in seconds")
        length = info["parameters"]["thalamic"]["interval_ms"] / 1000.0
        before = info["parameters"]["thalamic"]["onset_ms"] / 1000.0
        for onset in onsets:
            nwb.add_trial(
                start_time=onset - before,
                stop_time=onset - before + length,
                condition=info["condition"],
                onset_time=onset,
            )
    else:
        length = analysis["trial_ms"] / 1000.0
        for k in range(int(round(duration_s / length, 6))):
            nwb.add_trial(
                start_time=k * length, stop_time=(k + 1) * length, condition=info["condition"]
            )
    target = source.with_suffix(".nwb")
    with NWBHDF5IO(str(target), "w") as handle:
        handle.write(nwb)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sources", type=Path, nargs="+")
    for source in parser.parse_args().sources:
        target = to_nwb(source)
        print(f"{target.name}: {target.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
