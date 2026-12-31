"""Does the weight spread of the authors' first public code bring L2/3e to Figure 10B?

Consumes: two JSON files of ``compare_figure_10.py``, seeds 2, 3 and 4 in both:
``results/figure_10_networks.json`` and ``results/figure_10_sd_2014.json``, whose runs add
``l4e_to_l23e_sd_2014.toml`` (175.6 +/- 8.8 pA instead of 175.6 +/- 17.6 pA).
Produces: a JSON file (``--output``) and a table on the screen.
Working hypothesis: the networks are independent. With three networks per side the normal law
of the means cannot be checked.

Fixed on 29 December 2026, before these runs (docs/gouvernance/DECISIONS.md, D068): the setting
is compatible with the figure if the 95 % Student interval of L2/3e between networks contains
the figure and if the gap over the eight populations (``thalamic_cause.py``) decreases for each
seed; otherwise it is discarded. The other populations are described.

    python references/pd14/thalamic_sd_2014.py REFERENCE.json SD_2014.json --output SUMMARY.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from neurovisnn.core.stats import mean_interval

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inm6_thalamic_compare import MEASURE, OURS, QUESTION, SEEDS, welch
from thalamic_cause import gap

SUFFIX = "_l4e_to_l23e_sd_2014"


def verdict(low: float, high: float, figure: float, gaps: list[tuple[float, float]]) -> str:
    """``gaps``: for each seed, with the setting of 2014 and with ours."""
    if low <= figure <= high and all(new < old for new, old in gaps):
        return "compatible with the figure"
    return "discarded"


def summarise(reference: dict, changed: dict) -> dict:
    def values(report: dict, title: str) -> dict[str, float]:
        if title not in report:
            raise SystemExit(f"{title}: run not found")
        return {name: row[MEASURE] for name, row in report[title]["populations"].items()}

    figure = values(reference, "Figure 10")
    old = [values(reference, OURS.format(s)) for s in SEEDS]
    new = [values(changed, OURS.format(s) + SUFFIX) for s in SEEDS]
    gaps = [(gap(a, figure), gap(b, figure)) for a, b in zip(new, old, strict=True)]
    if any(value is None for pair in gaps for value in pair):
        raise SystemExit("a population does not respond: the gap is not defined")
    out = {"measure": MEASURE, "seeds": list(SEEDS), "populations": {}}
    for name, target in figure.items():
        by_seed = [run[name] for run in new]
        interval = mean_interval(by_seed)
        mean, half = float(interval["mean"]), float(interval["half_width"])
        out["populations"][name] = {
            "figure_10b": target,
            "by_seed": by_seed,
            "mean": mean,
            "low": mean - half,
            "high": mean + half,
            "sd_2014_minus_reference": welch(by_seed, [run[name] for run in old]),
        }
    out["gaps"] = [
        {"seed": s, "sd_2014": a, "reference": b} for s, (a, b) in zip(SEEDS, gaps, strict=True)
    ]
    row = out["populations"][QUESTION]
    out["verdict"] = verdict(row["low"], row["high"], row["figure_10b"], gaps)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("changed", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = (args.reference, args.changed)
    out = summarise(*(json.loads(path.read_text(encoding="utf-8")) for path in paths))
    for name, row in out["populations"].items():
        d = row["sd_2014_minus_reference"]
        print(
            f"{name:6} figure {row['figure_10b']:5.1f}; spread of 2014 {row['mean']:.1f} "
            f"[{row['low']:.1f}, {row['high']:.1f}]; minus reference {d['difference']:+.1f} "
            f"[{d['low']:+.1f}, {d['high']:+.1f}]"
        )
    for row in out["gaps"]:
        print(f"seed {row['seed']}: gap {row['sd_2014']:.3f}, reference {row['reference']:.3f}")
    print(out["verdict"])
    if args.output:
        text = json.dumps(out, indent=2) + "\n"
        args.output.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
