"""Compare our rates with the reference data published with the authors' current implementation.

Consumes: the folder ``data_T10s`` of the archive ``data_T10s.tgz`` of Zenodo record
10.5281/zenodo.18957278 (CC BY 4.0; ten realizations of 10 s, simulated with NEST 3.8.0 by
the PyNEST implementation of github.com/INM-6/microcircuit-PD14-model), read only, and
``results/authors_comparison.json`` for our run of 60 s.
Produces: a JSON file of the numbers (``--output``) and a table on the screen.
Working hypothesis: the population rate of a realization is the number of spikes of the
population in the observation window of the authors' analysis, from the end of the warm-up
to the end of the run (``t_presim`` to ``t_presim + t_sim`` of ``sim_dict.json``), divided by
the number of neurons and the length of the window. The spread between the ten realizations
is the variability of the model from one network to another; it is the yardstick for our run.

The rates are recounted from the spike files, not taken from ``rates.json``; the two are
compared and a difference stops the script. This comparison was decided after the
authors' reference data were received (22 December 2026): it is exploratory.

    python references/pd14/compare_inm6_reference.py DATA_T10S_FOLDER \\
        --output references/pd14/results/inm6_reference_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Sibling script, not a package: found through the path above.
from compare_authors import AUTHORS_HZ

#: Names of the populations in the authors' files, in the order of ``population_nodeids.dat``,
#: and ours.
POPULATIONS = {
    "L23E": "L2/3e",
    "L23I": "L2/3i",
    "L4E": "L4e",
    "L4I": "L4i",
    "L5E": "L5e",
    "L5I": "L5i",
    "L6E": "L6e",
    "L6I": "L6i",
}
#: Lines of comments and column names at the top of a spike file of NEST 3.8.
SPIKE_FILE_HEADER_LINES = 3
#: Largest difference allowed between our recount and ``rates.json``, in Hz (one spike in
#: 10 s is 0.1 Hz for one neuron; population means agree far below that).
RECOUNT_TOLERANCE_HZ = 1e-6
#: Our run compared with the realizations: the run of 60 s with the authors' parameters.
OUR_RUN = "spontaneous_scale1_seed1_connectivity_4_decimals_authors_parameters"


def realization_rates(folder: Path) -> tuple[dict[str, float], dict]:
    """Population rates of one realization, recounted from its spike files."""
    sim = json.loads((folder / "sim_dict.json").read_text(encoding="utf-8"))
    start = sim["t_presim"]
    stop = sim["t_presim"] + sim["t_sim"]
    bounds = np.loadtxt(folder / "population_nodeids.dat", dtype=int, ndmin=2)
    if len(bounds) != len(POPULATIONS):
        raise SystemExit(f"{folder}: {len(bounds)} populations, {len(POPULATIONS)} expected")
    senders = []
    files = sorted(folder.glob("spike_recorder-*.dat"))
    if not files:
        raise SystemExit(f"{folder}: no spike file; extract data_T10s.tgz first")
    for path in files:
        table = np.loadtxt(path, skiprows=SPIKE_FILE_HEADER_LINES, ndmin=2)
        if table.size == 0:
            continue
        inside = (table[:, 1] > start) & (table[:, 1] <= stop)
        senders.append(table[inside, 0].astype(int))
    senders = np.concatenate(senders)
    seconds = (stop - start) / 1000.0
    rates = {}
    for ours, (first, last) in zip(POPULATIONS.values(), bounds, strict=True):
        size = last - first + 1
        count = np.count_nonzero((senders >= first) & (senders <= last))
        rates[ours] = count / size / seconds
    published = json.loads((folder / "rates.json").read_text(encoding="utf-8"))
    for theirs, ours in POPULATIONS.items():
        difference = abs(float(np.mean(published[theirs])) - rates[ours])
        if difference > RECOUNT_TOLERANCE_HZ:
            raise SystemExit(
                f"{folder.name} {ours}: recount differs from rates.json by {difference:.2e} Hz;"
                " check the observation window"
            )
    net = json.loads((folder / "net_dict.json").read_text(encoding="utf-8"))
    settings = {
        "rng_seed": sim["rng_seed"],
        "window_ms": [start, stop],
        "V0_type": net["V0_type"],
        "bg_input_type": net["bg_input_type"],
    }
    return rates, settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", type=Path, help="folder data_T10s of the extracted archive")
    parser.add_argument(
        "--ours",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "authors_comparison.json",
    )
    parser.add_argument("--output", type=Path, help="JSON file of the numbers")
    args = parser.parse_args()

    folders = sorted(p for p in args.data.glob("seed-*") if p.is_dir())
    if len(folders) < 2:
        parser.error(f"{args.data}: at least two seed-* folders are needed for a spread")
    per_seed, settings = {}, {}
    for folder in folders:
        per_seed[folder.name], settings[folder.name] = realization_rates(folder)
    kinds = {(s["V0_type"], s["bg_input_type"]) for s in settings.values()}
    if len(kinds) != 1:
        raise SystemExit(f"realizations differ in their settings: {sorted(kinds)}")

    ours = json.loads(args.ours.read_text(encoding="utf-8"))["runs"][OUR_RUN]["populations"]
    report: dict = {
        "source": "doi:10.5281/zenodo.18957278, data_T10s.tgz",
        "realizations": settings,
        "per_realization_hz": per_seed,
        "populations": {},
    }
    print(f"{len(folders)} realizations, V0_type and background: {kinds.pop()}")
    print("pop     ours 60 s  documented  realizations mean +/- sd   ours - mean, in sd")
    for name in POPULATIONS.values():
        values = np.array([per_seed[seed][name] for seed in per_seed])
        mean, spread = float(values.mean()), float(values.std(ddof=1))
        rate = ours[name]["rate_hz"]
        row = {
            "realizations_mean_hz": mean,
            "realizations_sd_hz": spread,
            "realizations_min_hz": float(values.min()),
            "realizations_max_hz": float(values.max()),
            "ours_60s_hz": rate,
            "documented_hz": AUTHORS_HZ[name],
            "ours_minus_mean_in_sd": (rate - mean) / spread if spread > 0 else None,
            "documented_minus_mean_in_sd": (AUTHORS_HZ[name] - mean) / spread
            if spread > 0
            else None,
        }
        report["populations"][name] = row
        z = row["ours_minus_mean_in_sd"]
        print(
            f"{name:6}  {rate:8.3f}  {AUTHORS_HZ[name]:10.3f}  "
            f"{mean:8.3f} +/- {spread:.4f}         " + (f"{z:+.1f}" if z is not None else "n/a")
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
