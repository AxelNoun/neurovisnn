"""Write the article with its results read from the result files.

Consumes: ``paper/article.src.md`` (the text, with names between double braces) and
the committed result files under ``references/``.
Produces: ``paper/article.md``. Do not edit that file by hand.
Working hypothesis: a number typed by hand ends up differing from its source, so the
results and the settings of the use cases are never typed. What no file holds in a
readable form is typed, and listed in ``TYPED`` with the document that says it.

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
#: Typed in the text: the words of the article, then where the same fact is written.
TYPED = {
    "83.2 ± 1.3 %": ("references/order/README.md", "83.2 ± 1.3 %"),
    "about 0.3 billion synapses": ("references/pd14/README.md", "about 0.3 billion synapses"),
    "averages 100 networks": ("references/pd14/README.md", "averages 100 networks"),
}

#: 97.5 % quantile of Student's t with 9 degrees of freedom (ten seeds).
T_975_DF9 = 2.2621571627982364


def _load(path: str) -> dict:
    return json.loads((REFERENCES / path).read_text(encoding="utf-8"))


def _settings(path: str) -> dict:
    return tomllib.loads((REFERENCES / path).read_text(encoding="utf-8"))


def _find(path: str, pattern: str) -> str:
    """The first group of ``pattern`` in a file of the repository."""
    found = re.search(pattern, (HERE.parent / path).read_text(encoding="utf-8"))
    if found is None:
        raise SystemExit(f"{path} no longer says: {pattern}")
    return found.group(1)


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
    settings = _settings("shd/hparams.toml")["network"]
    reference, criterion = summary["reference"], summary["criterion_D027"]
    out |= {
        "shd_inputs": str(settings["n_inputs"]),
        "shd_hidden": str(settings["n_hidden"]),
        "shd_classes": str(settings["n_classes"]),
        "shd_chance": _percent(1 / settings["n_classes"], 0),
        "shd_pub": _percent(reference["mean"]),
        "shd_pub_sd": _percent(reference["sd"]),
        "shd_pub_n": str(reference["n_experiments"]),
        "shd_crit_low": _percent(criterion["low"]),
        "shd_crit_high": _percent(criterion["high"]),
    }
    names = {"intact": "intact", "cut": "recurrence cut", "resc": "cut, stronger input"}
    for short, name in names.items():
        out[f"res_{short}"] = _percent(conditions[name]["accuracy"]["mean"])
        out[f"res_rate_{short}"] = f"{conditions[name]['mean_hidden_rate_hz']['mean']:.1f}"
    return out


def _synaptic_input() -> dict[str, str]:
    runs = list(_load("synaptic_input/results.json").values())
    by_size = {
        sum(run["sizes"].values()): [
            p["rms_over_mean"] for p in run["random"]["projections"].values()
        ]
        for run in runs
    }
    small, large = min(by_size), max(by_size)
    met = [p["criterion_met"] for p in runs[0]["random"]["projections"].values()]
    if sum(runs[0]["sizes"].values()) != small:
        raise SystemExit("synaptic_input/results.json: the first run is no longer the smallest")
    limit = float(runs[0]["random"]["criterion"].split("<")[1])
    return {
        "syn_small": str(small),
        "syn_large": str(large),
        "syn_limit": _percent(limit, 0),
        "syn_failed": str(met.count(False)),
        "syn_total": str(len(met)),
        "syn_small_low": _percent(min(by_size[small]), 0),
        "syn_small_high": _percent(max(by_size[small]), 0),
        "syn_large_low": _percent(min(by_size[large])),
        "syn_large_high": _percent(max(by_size[large])),
    }


def _microcircuit() -> dict[str, str]:
    comparison = _load("pd14/results/comparison_seed1.json")
    run_info = comparison["spontaneous_scale1_seed1"]
    main = run_info["populations"]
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
    networks = _load("pd14/results/thalamic_networks.json")["populations"]
    new = networks["L2/3e"]["new_networks"]
    inm6 = _load("pd14/results/inm6_thalamic.json")
    inm6_l23e, inm6_l5e = (inm6["populations"][name] for name in ("L2/3e", "L5e"))
    gap = inm6_l23e["authors_minus_ours"]
    cause = _load("pd14/results/thalamic_cause.json")["runs"][
        "thalamic_scale1_seed1_connectivity_4_decimals_authors_parameters_thalamic_120_hz"
        "_l4e_to_l23e_not_doubled"
    ]
    spread = _load("pd14/results/thalamic_sd_2014.json")
    sd14 = spread["populations"]["L2/3e"]
    if any(row["sd_2014"] >= row["reference"] for row in spread["gaps"]):
        raise SystemExit("the gap no longer decreases in each network: change section 3.2")
    three = _load("pd14/results/other_seeds_10s.json")
    reference = _load("pd14/results/inm6_reference_comparison.json")["populations"]
    # The four populations that the text names.
    gaps = [abs(reference[p]["ours_minus_mean_in_sd"]) for p in ("L4e", "L4i", "L5i", "L6i")]
    poisson = _load("pd14/results/inm6_runs.json")["poisson_optimized"]["rates_hz"]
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
        **{
            f"pd14_3dec_{seed}": format(
                three[f"spontaneous_scale1_seed{seed}"]["populations"]["L2/3e"]["rate_hz"], ".2f"
            )
            for seed in (2, 3)
        },
        "ref_l4e": f"{reference['L4e']['realizations_mean_hz']:.2f}",
        "ref_l4e_ours": f"{authors['L4e']['rate_hz']:.2f}",
        "ref_l4e_poisson": f"{poisson['L4e']:.2f}",
        "ref_sd_low": f"{min(gaps):.0f}",
        "ref_sd_high": f"{max(gaps):.0f}",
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
        "pd14_n": f"{sum(run_info['sizes'].values()):,}",
        "pd14_nest": run_info["versions"]["nest"],
        "pd14_s": f"{run_info['duration_ms'] / 1000:.0f}",
        "pd14_others": str(
            math.ceil(100 * max(abs(main[p]["relative_difference"]) for p in ("L4e", "L5e", "L6e")))
        ),
        "pd14_th": f"{figure['thalamic_scale1_seed1']['thalamic_rate_hz']:.0f}",
        "pd14_th120": f"{figure['thalamic_scale1_seed1_thalamic_120_hz']['thalamic_rate_hz']:.0f}",
        "pd14_pulses": str(comparison["thalamic_scale1_seed1"]["n_pulses"]),
        "pd14_shown": _find("references/pd14/draw_activity.py", r"SHOWN_ABOVE = ([\d.]+)"),
        "pd14_nproj": str(_count_projections()),
        "fig_l4e": f"{published['L4e'][extra]:.1f}",
        "fig_l23e": f"{published['L2/3e'][extra]:.1f}",
        "fig_l5e": f"{published['L5e'][extra]:.1f}",
        "net_n": str(new["n"]),
        "net_l23e": f"{new['mean']:.1f}",
        "net_l23e_low": f"{new['low']:.1f}",
        "net_l23e_high": f"{new['high']:.1f}",
        "net_l5e": f"{networks['L5e']['new_networks']['mean']:.1f}",
        "cause_l23e": f"{cause['extra_per_100_neurons']['L2/3e']:.1f}",
        "sd14_l23e": f"{sd14['mean']:.1f}",
        "sd14_l23e_low": f"{sd14['low']:.1f}",
        "sd14_l23e_high": f"{sd14['high']:.1f}",
        "inm_n": str(len(inm6["seeds"])),
        "inm_l23e": f"{inm6_l23e['authors']['mean']:.1f}",
        "inm_l23e_low": f"{inm6_l23e['authors']['low']:.1f}",
        "inm_l23e_high": f"{inm6_l23e['authors']['high']:.1f}",
        "inm_diff": f"{gap['difference']:.1f}",
        "inm_diff_low": f"{gap['low']:.1f}",
        "inm_diff_high": f"{gap['high']:.1f}",
        "inm_l5e": f"{inm6_l5e['authors']['mean']:.1f}",
        "inm_l5e_low": f"{inm6_l5e['authors']['low']:.1f}",
        "inm_l5e_high": f"{inm6_l5e['authors']['high']:.1f}",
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
    settings = _settings("order/hparams.toml")
    task = settings["task"]
    first = _load("order/results/first_spikes.json")
    every = first["all_seeds"]
    early = "first_output_spike_before_the_second_event"
    if first["seeds"]["0"][early] != first["seeds"]["0"]["with_an_output_spike"]:
        raise SystemExit("seed 0 has an exception: 'always' in section 3.3 is no longer true")
    half = T_975_DF9 * accuracy["sample_sd"] / math.sqrt(summary["n_seeds"])
    close = [seed["test"]["by_delay"][0] for seed in seeds]
    if len(seeds) != 10 or any(row["steps"] != [1, 2] for row in close):
        raise SystemExit("the result files of references/order are not those this script expects")
    return {
        "ord_n": str(summary["n_seeds"]),
        "ord_steps": str(task["n_steps"]),
        "ord_codes": str(task["n_codes"]),
        "ord_bg": str(task["n_background"]),
        "ord_wrong": _percent(1 - task["label_agreement"], 0),
        "ord_hidden": str(settings["network"]["n_hidden"]),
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
        "ord_first": f"{first['seeds']['0']['with_an_output_spike']:,}",
        "ord_first_all": f"{every['with_an_output_spike']:,}",
        "ord_late": str(every["with_an_output_spike"] - every[early]),
    }


def _recordings() -> dict[str, str]:
    check = _load("recordings/results/check.json")
    parts = [*check["nwb_000140"].values(), check["nwb_000006"], check["neo_i140703"]]
    if any(part["cells_that_differ"] for part in parts):
        raise SystemExit("a reading differs: the sentence of section 3.4 is no longer true")
    return {
        "rec_sessions": str(check["nwb_000006"]["sessions"]),
        "rec_cells": f"{sum(part['cells'] for part in parts) / 1e6:.0f}",
    }


def _comparison() -> dict[str, str]:
    elephant, cost = (
        _load("comparison/results/elephant.json"),
        _load("comparison/results/cost.json"),
    )
    populations = dict(elephant["populations"])
    thalamus = populations.pop("Th")
    if not elephant["agree"] or any(
        row["spikes_missing_from_the_picture"] for row in populations.values()
    ):
        raise SystemExit("Elephant disagrees: section 3.5 is no longer true")
    reading = cost["seconds"]["reading the two files"]
    audit = sum(value for label, value in cost["seconds"].items() if label.startswith("audit"))
    return {
        "ele_version": elephant["versions"]["elephant"],
        "ele_populations": {8: "eight"}[len(populations)],
        "ele_bins": str(sum(row["bins"] for row in populations.values())),
        "ele_lost": str(thalamus["spikes_missing_from_the_picture"]),
        "cost_total": f"{cost['total_seconds']:.0f}",
        "cost_reading": f"{reading:.0f}",
        "cost_rest": f"{cost['total_seconds'] - reading:.1f}",
        "cost_audit": f"{audit:.1f}",
    }


def _package() -> dict[str, str]:
    """The tolerance of the audit, and the environments in which frames were compared."""
    page = (HERE.parent / "docs" / "reproducibility.md").read_text(encoding="utf-8")
    # Rows of the table whose second column starts with a count: "| 8: Ubuntu ...", or "| the
    # same 5 as R2". The legend is left out: the text speaks of the narratives and the layouts.
    rows = re.findall(
        r"^\| ((?:Synthetic|Made-up|Training).*?) \| (?:the same )?(\d+)[: ]", page, re.MULTILINE
    )
    counts = [int(n) for _, n in rows]
    if len(counts) != 7:  # five narratives and two more layouts
        raise SystemExit("docs/reproducibility.md: the table of environments has changed")
    exponent = _find("src/neurovisnn/core/audit.py", r"tolerance_hz: float = 1e-(\d+)")
    return {
        "audit_tolerance": f"$10^{{-{exponent}}}$",
        "env_low": str(min(counts)),
        "env_high": str(max(counts)),
    }


def check_typed(source: str) -> None:
    for words, (path, same) in TYPED.items():
        if words not in source or same not in (HERE.parent / path).read_text(encoding="utf-8"):
            raise SystemExit(f"typed number '{words}' and {path} no longer agree")


def build() -> str:
    """The article, every name replaced; an unknown or unused name is an error."""
    parts = (_shd, _synaptic_input, _microcircuit, _order, _recordings, _comparison, _package)
    numbers = {name: value for part in parts for name, value in part().items()}
    source = SOURCE.read_text(encoding="utf-8")
    used = set(re.findall(r"\{\{(\w+)\}\}", source))
    if used != set(numbers):
        raise SystemExit(f"names without a match: {sorted(used ^ set(numbers))}")
    check_typed(source)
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
