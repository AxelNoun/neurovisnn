"""Compare our runs with the implementation of the model published by its authors.

Consumes: ``.npz`` files of ``simulate.py``, spontaneous, at full scale. The first
one, of 60 s, also gives the spread of the rates between neurons.
Produces: a JSON file of the numbers (``--output``) and a table on the screen.
Working hypothesis: the rates of the article are means over 1000 neurons drawn at
random from each population (caption of its Figure 6). Their standard error is
then the spread between neurons divided by the square root of 1000, corrected for
the size of the population. The error of the rates of the authors' implementation,
which come from one run, is not known and not counted.

This was decided after the result of ``compare.py`` was seen: it explains that
result and does not replace it.

    python references/pd14/compare_authors.py RUN_60_S.npz [OTHER_RUN.npz ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

#: "full_mean_rates" in the documentation of NEST 3.8, page "PyNEST Microcircuit: Network
#: Parameters" (read on 22 December 2026): one run of the authors' implementation, in Hz.
AUTHORS_HZ = {
    "L2/3e": 0.903,
    "L2/3i": 2.965,
    "L4e": 4.414,
    "L4i": 5.876,
    "L5e": 7.569,
    "L5i": 8.633,
    "L6e": 1.105,
    "L6i": 7.829,
}
#: Article: Table 6 for the excitatory populations, Figure 6B (read_figure_6b.py) for the others.
ARTICLE_HZ = {
    "L2/3e": 0.86,
    "L2/3i": 2.890,
    "L4e": 4.45,
    "L4i": 5.798,
    "L5e": 7.59,
    "L5i": 8.607,
    "L6e": 1.09,
    "L6i": 7.732,
}
#: Neurons per population behind the rates of the article (caption of Figure 6).
ARTICLE_SAMPLE = 1000


def standard_error(rates: np.ndarray, sample: int) -> float:
    """Standard error of the mean of ``sample`` neurons drawn without replacement."""
    correction = 1.0 - sample / rates.size
    return float(rates.std(ddof=1) * math.sqrt(correction / sample))


def neuron_rates(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    with np.load(path) as data:
        info = json.loads(str(data["info"]))
        if info["condition"] != "spontaneous" or info["scale"] != 1.0:
            raise SystemExit(f"{path.name}: a spontaneous run at full scale is needed")
        seconds = info["duration_ms"] / 1000.0
        return info, {
            name: np.bincount(data[f"unit:{name}"], minlength=size) / seconds
            for name, size in info["sizes"].items()
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, help="JSON file of the numbers")
    args = parser.parse_args()
    report: dict = {"runs": {}, "article_against_authors": {}}
    for position, path in enumerate(args.runs):
        info, rates = neuron_rates(path)
        if position == 0:
            if info["duration_ms"] < 60_000.0:
                parser.error("the first run must last 60 s, as in the article")
            errors = {name: standard_error(r, ARTICLE_SAMPLE) for name, r in rates.items()}
        rows = {}
        print(path.stem)
        for name, values in rates.items():
            rate = float(values.mean())
            rows[name] = {
                "rate_hz": rate,
                "relative_difference_to_authors": rate / AUTHORS_HZ[name] - 1.0,
                "article_minus_run_in_standard_errors": (ARTICLE_HZ[name] - rate) / errors[name],
            }
            print(
                f"  {name:6} {rate:.3f} Hz  authors {AUTHORS_HZ[name]:.3f} "
                f"({100 * rows[name]['relative_difference_to_authors']:+.1f} %)  "
                f"article {ARTICLE_HZ[name]:.3f} "
                f"({rows[name]['article_minus_run_in_standard_errors']:+.2f} standard errors)"
            )
        report["runs"][path.stem] = {"duration_ms": info["duration_ms"], "populations": rows}
    print("article against the authors' implementation")
    for name, error in errors.items():
        z = (ARTICLE_HZ[name] - AUTHORS_HZ[name]) / error
        report["article_against_authors"][name] = {
            "standard_error_hz": error,
            "difference_in_standard_errors": z,
        }
        print(f"  {name:6} standard error {error:.3f} Hz, difference {z:+.2f} standard errors")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
