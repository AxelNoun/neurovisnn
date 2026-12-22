"""Population rates of runs of the authors' current implementation, made with ``inm6/*.yaml``.

Consumes: output folders of ``microcircuit --params references/pd14/inm6/<name>.yaml run``
(github.com/INM-6/microcircuit-PD14-model, GPL-2.0-or-later, run in its own environment;
nothing of it is copied here): ``params.json``, ``population_nodeids.dat`` and the spike files,
read only.
Produces: a JSON file of the numbers (``--output``) and a table on the screen.
Working hypothesis: as in ``compare_inm6_reference.py``, the rate of a population is its number
of spikes from the end of the warm-up to the end of the run, divided by its number of neurons
and the length of that window. A run whose spike files stop before the end of that window is
refused: a run killed on the way (the kernel did it once, out of memory) writes no error.

These runs were decided after ``compare_inm6_reference.py`` was seen, to find the cause of the
gap it shows: they are exploratory. One network per setting.

    python references/pd14/inm6_run_rates.py RUN_FOLDER [RUN_FOLDER ...] \\
        --output references/pd14/results/inm6_runs.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

#: Our names of the populations, in the order of ``population_nodeids.dat``.
POPULATIONS = ("L2/3e", "L2/3i", "L4e", "L4i", "L5e", "L5i", "L6e", "L6i")
#: Lines of comments and column names at the top of a spike file of NEST 3.
SPIKE_FILE_HEADER_LINES = 3
#: A run is complete when some spike falls this close to its end (the last 1 % of 10 s holds
#: thousands of spikes in a full-scale network).
COMPLETE_WITHIN_MS = 100.0
#: Settings of params.json reported with the rates.
SETTINGS = ("CC_type", "V0_type", "rng_seed", "N_scaling", "K_scaling", "t_presim", "t_sim")


def nest_version(path: Path) -> str:
    """Version of NEST written in the first line of a spike file."""
    first = path.read_text(encoding="utf-8").split("\n", 1)[0]
    return first.split(":", 1)[1].strip() if first.startswith("# NEST version") else "unknown"


def run_rates(folder: Path) -> dict:
    params_file = folder / "params.json"
    if not params_file.is_file():
        # The implementation writes params.json after the simulation: no file, no finished run.
        raise SystemExit(f"{folder}: no params.json; the run did not finish or this is not a run")
    params = json.loads(params_file.read_text(encoding="utf-8"))
    start = params["t_presim"]
    stop = params["t_presim"] + params["t_sim"]
    bounds = np.loadtxt(folder / "population_nodeids.dat", dtype=int, ndmin=2)
    if len(bounds) != len(POPULATIONS):
        raise SystemExit(f"{folder}: {len(bounds)} populations, {len(POPULATIONS)} expected")
    files = sorted(folder.glob("spike_recorder-*.dat"))
    if not files:
        raise SystemExit(f"{folder}: no spike file")
    senders, last = [], -np.inf
    for path in files:
        try:
            table = np.loadtxt(path, skiprows=SPIKE_FILE_HEADER_LINES, ndmin=2)
        except ValueError as error:
            raise SystemExit(f"{path}: malformed line ({error}); was the run cut short?") from None
        if table.size == 0:
            continue
        last = max(last, float(table[:, 1].max()))
        inside = (table[:, 1] > start) & (table[:, 1] <= stop)
        senders.append(table[inside, 0].astype(int))
    if last < stop - COMPLETE_WITHIN_MS:
        raise SystemExit(f"{folder}: last spike at {last:.1f} ms, run ends at {stop:.1f} ms")
    senders = np.concatenate(senders)
    seconds = (stop - start) / 1000.0
    rates = {
        name: np.count_nonzero((senders >= first) & (senders <= end)) / (end - first + 1) / seconds
        for name, (first, end) in zip(POPULATIONS, bounds, strict=True)
    }
    return {
        "settings": {key: params[key] for key in SETTINGS},
        "nest": nest_version(files[0]),
        "window_ms": [start, stop],
        "rates_hz": rates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", type=Path, nargs="+", help="output folders of the runs")
    parser.add_argument("--output", type=Path, help="JSON file of the numbers")
    args = parser.parse_args()
    report = {path.name: run_rates(path) for path in args.runs}
    print("run                 background  V0         " + "  ".join(f"{n:>6}" for n in POPULATIONS))
    for name, run in report.items():
        settings = run["settings"]
        print(
            f"{name:18}  {settings['CC_type']:10}  {settings['V0_type']:9}  "
            + "  ".join(f"{run['rates_hz'][n]:6.3f}" for n in POPULATIONS)
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
