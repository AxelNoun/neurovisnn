"""Is the strong response of L2/3e to the thalamic pulse due to the draw of one network?

Consumes: a JSON file of ``compare_figure_10.py`` that holds one run per seed, at 120 Hz
with four decimals and the parameters of the authors.
Produces: a JSON file (``--output``) and a table on the screen: for each excitatory
population, the extra spikes per 100 neurons of each network, their mean and its 95 %
Student interval between networks, and the value of Figure 10B.
Working hypothesis: networks drawn with different seeds are independent, and the mean of the
20 pulses of a network is one observation. With three networks the normal law of these
means cannot be checked.

Fixed on 28 December 2026, before any run with seed 2, 3 or 4 (docs/gouvernance/DECISIONS.md,
D065). The question comes from seed 1, so seed 1 is left out of the answer: the interval of
the three new networks is compared with the figure for L2/3e. The other populations and the
four networks together are described only.

    python references/pd14/thalamic_networks.py FIGURE_10.json --output SUMMARY.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from neurovisnn.core.stats import mean_interval

RUN = re.compile(
    r"thalamic_scale1_seed(\d+)_connectivity_4_decimals_authors_parameters_thalamic_120_hz"
)
SEEN_FIRST = 1
NEW_SEEDS = (2, 3, 4)
QUESTION = "L2/3e"
DESCRIBED = ("L2/3e", "L4e", "L5e", "L6e")
MEASURE = "extra_per_100_neurons"


def verdict(low: float, high: float, figure: float) -> str:
    if low > figure:
        return "above the figure: the draw of the network does not explain the excess"
    if high < figure:
        return "below the figure"
    return "the figure is inside the interval: the draw of the network is not excluded"


def summarise(report: dict) -> dict:
    runs = {
        int(m[1]): report[title]["populations"] for title in report if (m := RUN.fullmatch(title))
    }
    if set(runs) != {SEEN_FIRST, *NEW_SEEDS}:
        raise SystemExit(f"runs of seeds {sorted(runs)}, expected 1 to 4")
    out = {"measure": MEASURE, "new_seeds": list(NEW_SEEDS), "populations": {}}
    for name in DESCRIBED:
        figure = report["Figure 10"]["populations"][name][MEASURE]
        row = {"figure_10b": figure, "by_seed": {s: runs[s][name][MEASURE] for s in sorted(runs)}}
        for label, seeds in (("new_networks", NEW_SEEDS), ("all_networks", sorted(runs))):
            found = mean_interval([runs[s][name][MEASURE] for s in seeds])
            mean, half = float(found["mean"]), float(found["half_width"])
            row[label] = {
                "n": found["n"],
                "mean": mean,
                "sd": float(found["sd"]),
                "low": mean - half,
                "high": mean + half,
            }
        out["populations"][name] = row
    new = out["populations"][QUESTION]["new_networks"]
    figure = out["populations"][QUESTION]["figure_10b"]
    out["verdict_L2/3e"] = verdict(new["low"], new["high"], figure)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = summarise(json.loads(args.report.read_text(encoding="utf-8")))
    for name, row in out["populations"].items():
        seeds = ", ".join(f"{v:.1f}" for v in row["by_seed"].values())
        new = row["new_networks"]
        print(
            f"{name:6} figure {row['figure_10b']:5.1f}; seeds 1 to 4: {seeds}; new networks "
            f"{new['mean']:.1f} [{new['low']:.1f}, {new['high']:.1f}]"
        )
    print(f"L2/3e: {out['verdict_L2/3e']}")
    if args.output:
        text = json.dumps(out, indent=2) + "\n"
        args.output.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
