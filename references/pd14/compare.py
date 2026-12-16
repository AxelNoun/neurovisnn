"""Compare the simulated microcircuit with the rates published in the article.

Consumes: one or two ``.nwb`` files written by ``to_nwb.py`` and the ``.npz``
files they come from.
Produces: a JSON file of the numbers (``--output``) and a table on the screen.
Working hypothesis: the criterion is the one of ``README.md``, written before
the first run. It applies to 60 s of the spontaneous condition at full scale; a
reduced or shorter run is reported without a verdict.

The rates are counted on the recordings that ``neurovisnn`` reads from the NWB
file, then counted again on the raw spikes of the simulation: a difference
stops the script.

    python references/pd14/compare.py references/pd14/data/spontaneous_scale1_seed1.nwb
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from neurovisnn.io.nir_adapter import EventCount, EventsNotOnGrid
from neurovisnn.io.nwb_adapter import recording_from_nwb, trials_column

#: Table 6 of the article, row "Model, Reference", in Hz.
PUBLISHED_HZ = {"L2/3e": 0.86, "L4e": 4.45, "L5e": 7.59, "L6e": 1.09}
#: Stars of Figure 6B, read by read_figure_6b.py. Reported, but not part of the criterion, which
#: was written before they were read.
FIGURE_6B_HZ = {"L2/3i": 2.890, "L4i": 5.798, "L5i": 8.607, "L6i": 7.732}
RATE_TOLERANCE = 0.20
MIN_MEAN_CV = 0.8
CRITERION_MS = 60_000.0
LAYERS = ("L2/3", "L4", "L5", "L6")
#: Time step of the recordings. Cortical neurons have a refractory period of 2 ms, so two of
#: their spikes never share a step; those of the thalamic Poisson cells can.
READ_DT_MS = 1.0
#: Our choices to describe the thalamic response, counted from the onset of the pulse.
RESPONSE_MS = 20.0
PEAK_WINDOW_MS = 50.0
#: Wider than the bin of the peak: a mean over 20 ms hides the dip that follows it.
COURSE_BIN_MS = 2.0


def load_raw(path: Path) -> tuple[dict, dict[str, tuple[np.ndarray, np.ndarray]]]:
    with np.load(path.with_suffix(".npz")) as data:
        info = json.loads(str(data["info"]))
        return info, {n: (data[f"step:{n}"], data[f"unit:{n}"]) for n in info["sizes"]}


def counts_read_by_the_package(path: Path, window_ms: float, raw: dict) -> dict[str, int]:
    """Spikes of each population over all trials, one trial in memory at a time.

    Stops when they are not those of the simulation. Spikes that share a step are
    merged in a recording; the reader says how many, and they are counted back.
    """
    totals = dict.fromkeys(raw, 0)
    for trial in range(len(trials_column(path, "condition"))):
        counts: dict[str, EventCount] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", EventsNotOnGrid)  # counted just below
            recording = recording_from_nwb(
                path,
                population="population",
                window_ms=(0.0, window_ms),
                dt_ms=READ_DT_MS,
                trials=[trial],
                counts=counts,
            )
        for name, grid in recording.spikes.items():
            totals[name] += int(np.count_nonzero(grid)) + counts[name].n_merged
    expected = {name: step.size for name, (step, _) in raw.items()}
    if totals != expected:
        raise SystemExit(f"the package read {totals} spikes, the simulation holds {expected}")
    return totals


def mean_cv(step: np.ndarray, unit: np.ndarray, min_spikes: int) -> tuple[float | None, int]:
    """Mean over neurons of the CV of the interspike intervals, and the number of neurons."""
    values = []
    for train in np.split(step, np.flatnonzero(np.diff(unit)) + 1):
        if train.size >= min_spikes:
            intervals = np.diff(train)
            values.append(intervals.std() / intervals.mean())
    return (float(np.mean(values)) if values else None), len(values)


def spontaneous(path: Path) -> dict:
    info, raw = load_raw(path)
    analysis, seconds = info["parameters"]["analysis"], info["duration_ms"] / 1000.0
    read = counts_read_by_the_package(path, analysis["trial_ms"], raw)
    out: dict = {"populations": {}}
    for name, size in info["sizes"].items():
        cv, n_cv = mean_cv(*raw[name], analysis["cv_min_spikes"])
        row = {"rate_hz": read[name] / size / seconds, "mean_cv": cv, "neurons_in_cv": n_cv}
        if name in PUBLISHED_HZ and info["scale"] == 1.0:
            row["published_hz"] = PUBLISHED_HZ[name]
            row["relative_difference"] = row["rate_hz"] / PUBLISHED_HZ[name] - 1.0
        if name in FIGURE_6B_HZ and info["scale"] == 1.0:
            row["figure_6b_hz"] = FIGURE_6B_HZ[name]
            row["relative_difference"] = row["rate_hz"] / FIGURE_6B_HZ[name] - 1.0
        out["populations"][name] = row
    rows = out["populations"]
    if info["scale"] != 1.0:
        out["criterion"] = "not applied: reduced scale"
        return out
    if info["duration_ms"] < CRITERION_MS:
        out["criterion"] = "not applied: run shorter than 60 s"
        return out
    rate = {name: row["rate_hz"] for name, row in rows.items()}
    out["criterion"] = {
        "rates_within_20_percent": {
            name: abs(rows[name]["relative_difference"]) <= RATE_TOLERANCE for name in PUBLISHED_HZ
        },
        "inhibitory_above_excitatory": {la: rate[la + "i"] > rate[la + "e"] for la in LAYERS},
        "l5e_highest_excitatory": max(PUBLISHED_HZ, key=rate.get) == "L5e",
        "mean_cv_above_0.8": {
            name: row["mean_cv"] is not None and row["mean_cv"] > MIN_MEAN_CV
            for name, row in rows.items()
        },
    }
    return out


def thalamic(path: Path) -> dict:
    """Description of the response: no criterion, the article gives a figure only."""
    info, raw = load_raw(path)
    pulse, bin_ms = info["parameters"]["thalamic"], info["parameters"]["analysis"]["psth_bin_ms"]
    counts_read_by_the_package(path, pulse["interval_ms"], raw)
    steps_per_trial = round(pulse["interval_ms"] / info["resolution_ms"])
    onset = round(pulse["onset_ms"] / info["resolution_ms"])
    per_bin = round(bin_ms / info["resolution_ms"])
    response = round(RESPONSE_MS / info["resolution_ms"])
    peak_window = round(PEAK_WINDOW_MS / info["resolution_ms"])
    course = round(COURSE_BIN_MS / info["resolution_ms"])
    n_trials = len(info["onsets_ms"])
    rows = {}
    for name, size in info["sizes"].items():
        after = raw[name][0] % steps_per_trial - onset
        during = np.count_nonzero((after >= 0) & (after < response))
        histogram = np.bincount(after[(after >= 0) & (after < peak_window)] // per_bin)
        before = np.count_nonzero(after < 0)
        in_window = after[(after >= 0) & (after < peak_window)]
        per_course = np.bincount(in_window // course, minlength=peak_window // course)
        course_hz = per_course / size / n_trials / (COURSE_BIN_MS / 1000.0)
        rows[name] = {
            "rate_before_hz": before / size / n_trials / (pulse["onset_ms"] / 1000.0),
            "rate_first_20_ms_hz": during / size / n_trials / (RESPONSE_MS / 1000.0),
            "peak_ms": float(np.argmax(histogram) * bin_ms) if histogram.size else None,
            "max_2_ms_hz": float(course_hz.max()),
            "course_2_ms_hz": course_hz.round(3).tolist(),
        }
    return {"n_pulses": n_trials, "populations": rows, "criterion": "none: description only"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, help="JSON file of the numbers")
    args = parser.parse_args()
    report = {}
    for path in args.sources:
        info, _ = load_raw(path)
        result = (spontaneous if info["condition"] == "spontaneous" else thalamic)(path)
        keys = ("condition", "scale", "seed", "duration_ms", "sizes", "versions")
        report[path.stem] = {**{key: info[key] for key in keys}, **result}
        scale = info["scale"]
        warning = "" if scale == 1.0 else " - REDUCED SCALE, not comparable with the article"
        print(f"{path.stem}{warning}")
        for name, row in result["populations"].items():
            shown = {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
            shown.pop("course_2_ms_hz", None)  # in the JSON file only
            print(f"  {name:6}", "  ".join(f"{k}={v}" for k, v in shown.items()))
        print("  criterion:", json.dumps(result["criterion"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
