"""Are the rates drawn by Neurovisnn those that Elephant computes from the same spikes?

Consumes: the thalamic NWB file of the Zenodo deposit (doi:10.5281/zenodo.25827397) and the
``numbers.json`` that ``references/pd14/draw_activity.py --only R1`` writes from it (Figure 4).
Produces: a JSON file (``--output``) and a table on the screen.
Working hypothesis: Elephant, the analysis library of the Neo ecosystem, is taken as the accepted
standard. Nothing of Neurovisnn is imported here: the spike times are read with h5py, cut
around each pulse, and counted by ``elephant.statistics.time_histogram``.

Rule written before the first run. ``numbers.json`` holds six decimals, so every bin of the
eight cortical populations must agree within ``TOLERANCE_HZ``. The thalamus is described and not
tested: its Poisson sources can fire twice in the 1 ms step of the rendering, which merges the
two spikes and says so in a warning; Elephant keeps both.

    python references/comparison/compare_elephant.py THALAMIC.nwb NUMBERS.json --output OUT.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import h5py
import neo
import numpy as np
import quantities as pq
from elephant.statistics import time_histogram

#: Half a unit of the sixth decimal, and room for the floating point of the two counts.
TOLERANCE_HZ = 0.6e-6
BEFORE_MS, AFTER_MS = 20.0, 60.0  # window of draw_activity.py
THALAMUS = "Th"


def spikes_by_population(path: Path) -> tuple[dict, dict[str, list[np.ndarray]]]:
    """Notes of the file, and the spike times (ms) of each unit of each population."""
    with h5py.File(path, "r") as handle:
        info = json.loads(handle["general/notes"].asstr()[()])
        units = handle["units"]
        times = units["spike_times"][:] * 1000.0
        ends = units["spike_times_index"][:]
        names = units["population"].asstr()[:]
    out: dict[str, list[np.ndarray]] = {}
    for name, train in zip(names, np.split(times, ends[:-1]), strict=True):
        out.setdefault(str(name), []).append(train)
    return info, out


def elephant_rates(trains: list[np.ndarray], onsets_ms: list[float], bin_ms: float) -> np.ndarray:
    """Mean rate per neuron (Hz) in each bin: all the neurons in all the trials.

    The neurons of a trial are pooled in one train: the counts are the same, and one train per
    neuron and trial (1.5 million) was too slow to be practical.
    """
    pooled = np.concatenate(trains)
    length = BEFORE_MS + AFTER_MS
    cut = []
    for onset in onsets_ms:
        # The simulation step is 0.1 ms: rounding removes the error of the seconds.
        inside = np.round(pooled - (onset - BEFORE_MS), 6)
        inside = np.sort(inside[(inside >= 0) & (inside < length)])
        cut.append(neo.SpikeTrain(inside * pq.ms, t_stop=length * pq.ms))
    counts = time_histogram(cut, bin_size=bin_ms * pq.ms, output="counts").magnitude.ravel()
    return counts / (len(trains) * len(onsets_ms) * bin_ms / 1000.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("nwb", type=Path)
    parser.add_argument("numbers", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    drawn = json.loads(args.numbers.read_text(encoding="utf-8"))
    info, trains = spikes_by_population(args.nwb)
    if (
        set(trains) != set(drawn["rates_hz"])
        or len(info["onsets_ms"]) != (drawn["provenance"]["n_trials"])
    ):
        raise SystemExit("the picture was not drawn from this file")
    out = {
        "rule": "every bin of the eight cortical populations within tolerance_hz",
        "tolerance_hz": TOLERANCE_HZ,
        "versions": {name: version(name) for name in ("elephant", "neo", "numpy")},
        "n_trials": len(info["onsets_ms"]),
        "bin_ms": drawn["step_ms"],
        "populations": {},
    }
    start = time.perf_counter()
    for name, shown in drawn["rates_hz"].items():
        difference = np.array(shown) - elephant_rates(
            trains[name], info["onsets_ms"], drawn["step_ms"]
        )
        out["populations"][name] = {
            "bins": len(shown),
            "largest_difference_hz": float(np.abs(difference).max()),
            "spikes_missing_from_the_picture": round(
                -float(difference.sum()) * out["n_trials"] * len(trains[name])
                * drawn["step_ms"] / 1000.0
            ),
        }  # fmt: skip
        row = out["populations"][name]
        print(
            f"{name:6} {row['bins']} bins, largest difference {row['largest_difference_hz']:.1e} "
            f"Hz, spikes missing {row['spikes_missing_from_the_picture']}"
        )
    print(f"{time.perf_counter() - start:.0f} s")
    out["agree"] = all(
        row["largest_difference_hz"] <= TOLERANCE_HZ
        for name, row in out["populations"].items()
        if name != THALAMUS
    )
    print("agree" if out["agree"] else "DISAGREE")
    if args.output:
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
