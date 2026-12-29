"""Does the authors' own implementation give the strong response of L2/3e to the pulse?

Consumes: two JSON files of ``compare_figure_10.py``: ``results/figure_10_networks.json``
(``simulate.py``) and one with the runs of ``inm6_thalamic.py``, seeds 2, 3 and 4 in both.
Produces: a JSON file (``--output``) and a table on the screen: for each excitatory population
the mean of the authors' implementation with its 95 % Student interval between networks, and
its difference to ``simulate.py`` with a 95 % interval (Welch).
Working hypothesis: the networks are independent. The same seed does not give the same
network in the two scripts, so nothing is paired. With three networks per side the normal law
of the means cannot be checked.

Fixed on 29 December 2026, before any full-scale run of ``inm6_thalamic.py``
(docs/gouvernance/DECISIONS.md, D066). The answer is read on L2/3e only; the other populations
are described. The parameters being the same, this tests our script. It says nothing about the
code that drew the figure, which is older than the implementation used here.

    python references/pd14/inm6_thalamic_compare.py OURS.json THEIRS.json --output SUMMARY.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

from neurovisnn.core.stats import mean_interval, student_t_quantile

SEEDS = (2, 3, 4)
OURS = "thalamic_scale1_seed{}_connectivity_4_decimals_authors_parameters_thalamic_120_hz"
THEIRS = re.compile(r"inm6_thalamic_120_hz_seed(\d+)")
QUESTION = "L2/3e"
DESCRIBED = ("L2/3e", "L4e", "L5e", "L6e")
MEASURE = "extra_per_100_neurons"


def welch(first: list[float], second: list[float]) -> dict[str, float]:
    """Difference of the means, first minus second, and its 95 % interval."""
    a, b = mean_interval(first), mean_interval(second)
    va, vb = a["sd"] ** 2 / a["n"], b["sd"] ** 2 / b["n"]
    if va + vb == 0:
        raise ValueError("no spread in either group")
    df = (va + vb) ** 2 / (va**2 / a["df"] + vb**2 / b["df"])
    # The quantile takes whole degrees of freedom: rounded down, the interval is wider.
    half = student_t_quantile(0.975, math.floor(df)) * math.sqrt(va + vb)
    difference = float(a["mean"] - b["mean"])
    return {
        "difference": difference,
        "df": float(df),
        "low": float(difference - half),
        "high": float(difference + half),
    }


def verdict(low: float, figure: float) -> str:
    if low > figure:
        return "above the figure too: our script is not the origin of the excess"
    return "not above the figure: our script must be examined"


def summarise(ours: dict, theirs: dict) -> dict:
    found = {int(m[1]): theirs[t]["populations"] for t in theirs if (m := THEIRS.fullmatch(t))}
    if set(found) != set(SEEDS):
        raise SystemExit(f"runs of seeds {sorted(found)}, expected {list(SEEDS)}")
    out = {"measure": MEASURE, "seeds": list(SEEDS), "populations": {}}
    for name in DESCRIBED:
        figure = ours["Figure 10"]["populations"][name][MEASURE]
        a = [found[s][name][MEASURE] for s in SEEDS]
        b = [ours[OURS.format(s)]["populations"][name][MEASURE] for s in SEEDS]
        interval = mean_interval(a)
        mean, half = float(interval["mean"]), float(interval["half_width"])
        out["populations"][name] = {
            "figure_10b": figure,
            "authors_by_seed": a,
            "authors": {
                "mean": mean,
                "sd": float(interval["sd"]),
                "low": mean - half,
                "high": mean + half,
            },
            "ours_mean": float(mean_interval(b)["mean"]),
            "authors_minus_ours": welch(a, b),
        }
    row = out["populations"][QUESTION]
    out["verdict_L2/3e"] = verdict(row["authors"]["low"], row["figure_10b"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("ours", type=Path)
    parser.add_argument("theirs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = summarise(
        *(json.loads(path.read_text(encoding="utf-8")) for path in (args.ours, args.theirs))
    )
    for name, row in out["populations"].items():
        a, d = row["authors"], row["authors_minus_ours"]
        print(
            f"{name:6} figure {row['figure_10b']:5.1f}; authors' code {a['mean']:.1f} "
            f"[{a['low']:.1f}, {a['high']:.1f}]; ours {row['ours_mean']:.1f}; difference "
            f"{d['difference']:+.1f} [{d['low']:+.1f}, {d['high']:+.1f}]"
        )
    print(f"L2/3e: {out['verdict_L2/3e']}")
    if args.output:
        text = json.dumps(out, indent=2) + "\n"
        args.output.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
