"""Write the article with its results read from the result files.

Consumes: ``paper/article.src.md`` (the text, with names between double braces) and
the committed result files under ``references/``.
Produces: ``paper/article.md``. Do not edit that file by hand.
Working hypothesis: a result typed by hand ends up differing from its file, so the
results of the use cases are never typed. Settings and values taken from other
articles are typed in the text.

Standard library only. Run from anywhere:

    python paper/build.py            # writes paper/article.md
    python paper/build.py --check    # fails if paper/article.md is out of date
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parent / "references"
SOURCE = HERE / "article.src.md"
TARGET = HERE / "article.md"

POPULATIONS = ("L2/3e", "L2/3i", "L4e", "L4i", "L5e", "L5i", "L6e", "L6i")
#: 97.5 % quantile of Student's t with 9 degrees of freedom (ten seeds).
T_975_DF9 = 2.2621571627982364


def _load(path: str) -> dict:
    return json.loads((REFERENCES / path).read_text(encoding="utf-8"))


def _percent(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}"


def _shd() -> dict[str, str]:
    summary = _load("shd/results/summary.json")
    rescue = _load("shd/results/rescue_summary.json")
    interval = summary["student_interval_of_the_mean"]
    conditions = rescue["conditions"]
    change = rescue["differences_within_network"]["cut, stronger input minus recurrence cut"][
        "accuracy"
    ]
    out = {
        "shd_mean": _percent(summary["mean"]),
        "shd_sd": _percent(summary["sd_sample"]),
        "shd_low": _percent(interval["low"]),
        "shd_high": _percent(interval["high"]),
        "shd_n": str(summary["n_seeds"]),
        "shd_gap": _percent(-summary["mean_minus_reference"]),
        "res_diff": f"{100 * change['mean']:+.1f}",
        "res_diff_low": f"{100 * change['student_95']['low']:+.1f}",
        "res_diff_high": f"{100 * change['student_95']['high']:+.1f}",
    }
    names = {"intact": "intact", "cut": "recurrence cut", "resc": "cut, stronger input"}
    for short, name in names.items():
        out[f"res_{short}"] = _percent(conditions[name]["accuracy"]["mean"])
        out[f"res_rate_{short}"] = f"{conditions[name]['mean_hidden_rate_hz']['mean']:.1f}"
    return out


def _synaptic_input() -> dict[str, str]:
    runs = _load("synaptic_input/results.json").values()
    by_size = {
        sum(run["sizes"].values()): [
            p["rms_over_mean"] for p in run["random"]["projections"].values()
        ]
        for run in runs
    }
    return {
        "syn_small_low": _percent(min(by_size[50]), 0),
        "syn_small_high": _percent(max(by_size[50]), 0),
        "syn_large_low": _percent(min(by_size[2000])),
        "syn_large_high": _percent(max(by_size[2000])),
    }


def _microcircuit() -> dict[str, str]:
    main = _load("pd14/results/comparison_seed1.json")["spontaneous_scale1_seed1"]["populations"]
    authors = _load("pd14/results/authors_comparison.json")["runs"][
        "spontaneous_scale1_seed1_connectivity_4_decimals_authors_parameters"
    ]["populations"]
    decimals = _load("pd14/results/authors_comparison.json")["runs"]
    figure = _load("pd14/results/figure_10.json")
    pulse = figure["thalamic_scale1_seed1_thalamic_120_hz"]["populations"]
    pulse_authors = figure[
        "thalamic_scale1_seed1_connectivity_4_decimals_authors_parameters_thalamic_120_hz"
    ]["populations"]
    published = figure["Figure 10"]["populations"]
    rows = []
    for name in POPULATIONS:
        run = main[name]
        # The article prints the excitatory rates; the inhibitory ones are read in its Fig 6B.
        value = f"{run['published_hz']:.2f}" if "published_hz" in run else ""
        value = value or f"{run['figure_6b_hz']:.2f} (figure)"
        rows.append(
            f"| {name} | {value} | {run['rate_hz']:.2f} | "
            f"{100 * run['relative_difference']:+.1f} | {authors[name]['rate_hz']:.2f} |"
        )
    worst = max(abs(p["relative_difference_to_authors"]) for p in authors.values())
    extra = "extra_per_100_neurons"
    half = "extra_per_100_neurons_half_width_95"
    return {
        "pd14_l23e": f"{main['L2/3e']['rate_hz']:.2f}",
        "pd14_l23e_diff": _percent(main["L2/3e"]["relative_difference"], 0),
        "pd14_table": "\n".join(rows),
        # The text says "within": rounded up, never down.
        "pd14_auth_max": f"{math.ceil(1000 * worst) / 10:.1f}",
        **{
            f"pd14_4dec_{seed}": format(
                decimals[f"spontaneous_scale1_seed{seed}_connectivity_4_decimals"]["populations"][
                    "L2/3e"
                ]["rate_hz"],
                ".2f",
            )
            for seed in (1, 2)
        },
        "pd14_nproj": str(_count_projections()),
        "fig_l4e": f"{published['L4e'][extra]:.1f}",
        "fig_l23e": f"{published['L2/3e'][extra]:.1f}",
        "th_l4e": f"{pulse['L4e'][extra]:.1f}",
        "th_l23e": f"{pulse['L2/3e'][extra]:.1f}",
        "th_l23e_hw": f"{pulse['L2/3e'][half]:.1f}",
        "tha_l23e": f"{pulse_authors['L2/3e'][extra]:.1f}",
        "tha_l23e_hw": f"{pulse_authors['L2/3e'][half]:.1f}",
    }


def _count_projections() -> int:
    """Projections of non-zero probability in the published table."""
    text = (REFERENCES / "pd14" / "connectivity.toml").read_text(encoding="utf-8")

    def probabilities(node: object) -> list[float]:
        if isinstance(node, dict):
            return [x for value in node.values() for x in probabilities(value)]
        if isinstance(node, list):
            return [x for value in node for x in probabilities(value)]
        return [node] if isinstance(node, float) else []

    return sum(1 for p in probabilities(tomllib.loads(text)) if 0 < p < 1)


def _order() -> dict[str, str]:
    summary = _load("order/results/summary.json")
    seeds = [_load(f"order/results/seed_{n}.json") for n in range(summary["n_seeds"])]
    accuracy, criterion = summary["accuracy"], summary["criterion"]
    half = T_975_DF9 * accuracy["sample_sd"] / math.sqrt(summary["n_seeds"])
    close = [seed["test"]["by_delay"][0] for seed in seeds]
    if len(seeds) != 10 or any(row["steps"] != [1, 2] for row in close):
        raise SystemExit("the result files of references/order are not those this script expects")
    return {
        "ord_n": str(summary["n_seeds"]),
        "ord_ceiling": _percent(summary["ceiling"], 0),
        "ord_min": _percent(criterion["min_mean_accuracy"], 0),
        "ord_max": _percent(criterion["max_seed_accuracy"]),
        "ord_s_low": _percent(criterion["scrambled_accuracy"][0], 0),
        "ord_s_high": _percent(criterion["scrambled_accuracy"][1], 0),
        "ord_mean": _percent(accuracy["mean"]),
        "ord_sd": _percent(accuracy["sample_sd"]),
        "ord_low": _percent(accuracy["mean"] - half),
        "ord_high": _percent(accuracy["mean"] + half),
        "ord_highest": _percent(accuracy["highest"]),
        "ord_scr": _percent(summary["accuracy_order_scrambled_mean"]),
        "ord_found": _percent(statistics.mean(s["test"]["order_found"] for s in seeds)),
        "ord_close": _percent(statistics.mean(row["order_found"] for row in close)),
        # Counted once with the NumPy simulation; written in references/order/README.md.
        "ord_first": _from_readme(r"In the ([\d,]+) test recordings with an output spike"),
    }


def _from_readme(pattern: str) -> str:
    text = (REFERENCES / "order" / "README.md").read_text(encoding="utf-8")
    found = re.search(pattern, text)
    if found is None:
        raise SystemExit(f"references/order/README.md no longer says: {pattern}")
    return found.group(1)


def _recordings() -> dict[str, str]:
    check = _load("recordings/results/check.json")
    parts = [*check["nwb_000140"].values(), check["nwb_000006"], check["neo_i140703"]]
    if any(part["cells_that_differ"] for part in parts):
        raise SystemExit("a reading differs: the sentence of section 3.4 is no longer true")
    return {
        "rec_sessions": str(check["nwb_000006"]["sessions"]),
        "rec_cells": f"{sum(part['cells'] for part in parts) / 1e6:.0f}",
    }


def build() -> str:
    """The article, every name replaced; an unknown or unused name is an error."""
    numbers = {**_shd(), **_synaptic_input(), **_microcircuit(), **_order(), **_recordings()}
    source = SOURCE.read_text(encoding="utf-8")
    used = set(re.findall(r"\{\{(\w+)\}\}", source))
    if used != set(numbers):
        raise SystemExit(f"names without a match: {sorted(used ^ set(numbers))}")
    header = "<!-- Written by paper/build.py from paper/article.src.md. Do not edit. -->\n\n"
    return header + re.sub(r"\{\{(\w+)\}\}", lambda m: numbers[m.group(1)], source)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    text = build()
    if parser.parse_args(argv).check:
        same = TARGET.is_file() and TARGET.read_text(encoding="utf-8") == text
        print("up to date" if same else "paper/article.md is out of date: run paper/build.py")
        return 0 if same else 1
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {TARGET.name}, {len(text.split())} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
