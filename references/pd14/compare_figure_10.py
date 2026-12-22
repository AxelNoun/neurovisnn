"""Compare the response to the thalamic pulse with Figure 10 of Potjans and Diesmann (2014).

Consumes: the PDF of the article, doi:10.1093/cercor/bhs358 (not in this
repository; give its path), and ``.npz`` files of ``simulate.py thalamic`` at full scale.
Produces: a JSON file of the numbers (``--output``) and a table on the screen.
Working hypothesis: the curves of the figure are spike counts in bins of 0.5 ms, for the
numbers of recorded neurons given in its caption, as the caption says. Our counts are
brought to the same numbers of neurons. The figure does not show where zero is, so both
are measured from their mean before the pulse.
Panels E and F give two means for the excitatory populations, marked by stars: the extra
spikes per 100 neurons ("activated cells"), and the rate during the pulse divided by the
spontaneous rate. For our runs, "during the pulse" is the time of the gray bar of panel B.
The 95 % interval (Student) of the extra spikes is over the pulses of one network: it says
nothing about the spread between networks.

This is a description, not a test: no criterion was set for the thalamic condition. The
article averages 100 networks; each of our runs is one network that receives 20 pulses.
The curves are vector drawings and are read from the file. Needs ``pip install pypdfium2``.

    python references/pd14/compare_figure_10.py bhs358.pdf THALAMIC.npz [OTHER.npz ...]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

from neurovisnn.core.stats import mean_interval

#: Page 799 of the journal, counted from 0 in the PDF of the publisher.
PAGE = 14
#: Panel B on the page, in points from the bottom left corner: left, bottom, right, top.
PANEL = (260.0, 350.0, 394.0, 458.0)
#: Panels E and F, and the values at the bottom and at the top of their frames.
PANEL_E, LIMITS_E = (417.0, 350.0, 460.0, 460.0), (-5.0, 100.0)
PANEL_F, LIMITS_F = (417.0, 245.0, 460.0, 352.0), (0.0, 25.0)
#: Path segments of a star, as in Figure 6B.
STAR_SEGMENTS = 11
LAYERS = ("L2/3", "L4", "L5", "L6")
#: Neurons behind the counts (caption).
RECORDED = {
    "L2/3e": 500,
    "L2/3i": 141,
    "L4e": 529,
    "L4i": 132,
    "L5e": 117,
    "L5i": 25,
    "L6e": 347,
    "L6i": 71,
}
SCALE_BAR_SPIKES = 5.0
#: The gray bar marks the arrival of the thalamic spikes: the pulse plus the mean delay.
GRAY_BAR_MS = (1.5, 11.5)
BIN_MS = 0.5
#: Time range that is compared, and the part of it before the pulse.
WINDOW_MS = (-8.0, 28.0)
RESPONSE_MS = (0.0, 20.0)


def panel_paths(pdf: Path, panel: tuple[float, ...]) -> list[dict]:
    """Points and stroke of every drawing of the panel; a new subpath starts a new list."""
    import pypdfium2
    from pypdfium2 import raw

    page = pypdfium2.PdfDocument(pdf)[PAGE]
    found = []
    for item in page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH], max_depth=6):
        left, bottom, right, top = item.get_bounds()
        if left < panel[0] or bottom < panel[1] or right > panel[2] or top > panel[3]:
            continue
        subpaths: list[list[tuple[float, float]]] = []
        for index in range(raw.FPDFPath_CountSegments(item)):
            segment = raw.FPDFPath_GetPathSegment(item, index)
            x, y = ctypes.c_float(), ctypes.c_float()
            raw.FPDFPathSegment_GetPoint(segment, x, y)
            if raw.FPDFPathSegment_GetType(segment) == raw.FPDF_SEGMENT_MOVETO:
                subpaths.append([])
            subpaths[-1].append((x.value, y.value))
        red = ctypes.c_uint()
        others = [ctypes.c_uint() for _ in range(3)]
        raw.FPDFPageObj_GetStrokeColor(item, red, *others)
        found.append({"red": red.value, "subpaths": [np.array(s) for s in subpaths]})
    return found


def figure_curves(pdf: Path) -> dict[str, np.ndarray]:
    """Spike count of each population in the bins of ``bin_centres``."""
    paths = panel_paths(pdf, PANEL)
    curves = [p for p in paths if len(p["subpaths"]) == len(LAYERS) and len(p["subpaths"][0]) > 20]
    lines = [p for p in paths if [s.shape for s in p["subpaths"]] == [(2, 2)]]
    bars = [p["subpaths"][0] for p in lines if np.ptp(p["subpaths"][0][:, 0]) < 0.1]
    grays = [p["subpaths"][0] for p in lines if p["red"] > 100]
    if (len(curves), len(bars), len(grays)) != (2, 1, 1):
        raise SystemExit("the curves of Figure 10B were not found: another PDF?")
    per_spike = np.ptp(bars[0][:, 1]) / SCALE_BAR_SPIKES
    x0, x1 = sorted(grays[0][:, 0])
    per_ms = (x1 - x0) / (GRAY_BAR_MS[1] - GRAY_BAR_MS[0])
    out = {}
    for path in curves:
        kind = "i" if path["red"] > 100 else "e"
        subpaths = sorted(path["subpaths"], key=lambda s: -np.median(s[:, 1]))
        for layer, points in zip(LAYERS, subpaths, strict=True):
            time = GRAY_BAR_MS[0] + (points[:, 0] - x0) / per_ms
            # A step curve: at the centre of a bin the line is horizontal.
            out[layer + kind] = np.interp(bin_centres(), time, points[:, 1]) / per_spike
    return out


def figure_stars(pdf: Path, panel: tuple[float, ...], limits: tuple[float, float]) -> dict:
    """Value of the star of each excitatory population, on the axis of a panel."""
    shapes = [s for p in panel_paths(pdf, panel) for s in p["subpaths"]]
    frame = max((s for s in shapes if len(s) != STAR_SEGMENTS), key=lambda s: np.ptp(s, 0).prod())
    low, high = frame[:, 1].min(), frame[:, 1].max()
    # The last point of a star closes it; the mean of the ten others is its centre.
    centres = sorted({tuple(s[:10].mean(0).round(2)) for s in shapes if len(s) == STAR_SEGMENTS})
    if len(centres) != len(LAYERS):
        raise SystemExit(f"{len(centres)} stars found, {len(LAYERS)} expected: another PDF?")
    return {
        layer + "e": limits[0] + (y - low) / (high - low) * (limits[1] - limits[0])
        for layer, (_, y) in zip(LAYERS, centres, strict=True)
    }


def bin_centres() -> np.ndarray:
    return np.arange(WINDOW_MS[0] + BIN_MS / 2, WINDOW_MS[1], BIN_MS)


def run_curves(path: Path) -> tuple[dict, dict[str, np.ndarray], dict[str, float]]:
    """Counts of one row per pulse, and gain, of each population."""
    with np.load(path) as data:
        info = json.loads(str(data["info"]))
        if info["condition"] != "thalamic" or info["scale"] != 1.0:
            raise SystemExit(f"{path.name}: a thalamic run at full scale is needed")
        pulse, h = info["parameters"]["thalamic"], info["resolution_ms"]
        per_trial, onset = round(pulse["interval_ms"] / h), round(pulse["onset_ms"] / h)
        edges = np.round(np.arange(WINDOW_MS[0], WINDOW_MS[1] + BIN_MS / 2, BIN_MS) / h)
        begin, end = (round(ms / h) for ms in GRAY_BAR_MS)
        out, gains = {}, {}
        for name, recorded in RECORDED.items():
            trial, after = np.divmod(data[f"step:{name}"], per_trial)
            after = after - onset
            n_trials = len(info["onsets_ms"])
            counts, _, _ = np.histogram2d(
                trial, after, bins=(np.arange(n_trials + 1) - 0.5, edges - 0.5)
            )
            out[name] = counts * recorded / info["sizes"][name]
            during = np.count_nonzero((after >= begin) & (after < end)) / (end - begin)
            gains[name] = float(during / (np.count_nonzero(after < 0) / onset))
        return info, out, gains


def describe(curve: np.ndarray) -> dict[str, float]:
    """Peak and sum of the counts above their mean before the pulse."""
    time = bin_centres()
    above = curve - curve[time < 0].mean()
    response = (time > RESPONSE_MS[0]) & (time < RESPONSE_MS[1])
    return {
        "peak_spikes": float(above[response].max()),
        "peak_ms": float(time[response][above[response].argmax()]),
        "extra_spikes": float(above[response].sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, help="JSON file of the numbers")
    args = parser.parse_args()
    reference = figure_curves(args.pdf)
    activated = figure_stars(args.pdf, PANEL_E, LIMITS_E)
    columns = {"Figure 10": (None, reference, figure_stars(args.pdf, PANEL_F, LIMITS_F))}
    for path in args.runs:
        info, curves, gains = run_curves(path)
        columns[path.stem] = (info["parameters"]["thalamic"]["rate_hz"], curves, gains)
    report = {}
    for title, (rate, curves, gains) in columns.items():
        rows = {}
        print(title if rate is None else f"{title}: thalamic rate {rate:g} Hz")
        for name, recorded in RECORDED.items():
            curve = np.atleast_2d(curves[name])
            row = describe(curve.mean(0))
            row["extra_per_100_neurons"] = 100 * row["extra_spikes"] / recorded
            spread = mean_interval([100 * describe(c)["extra_spikes"] / recorded for c in curve])
            if spread is not None:
                row["extra_per_100_neurons_half_width_95"] = float(spread["half_width"])
            row["gain"] = gains.get(name)
            row["correlation_with_figure"] = float(
                np.corrcoef(curve.mean(0), reference[name])[0, 1]
            )
            if rate is None:
                row["activated_percent_panel_e"] = activated.get(name)
            rows[name] = row
            gain = "" if row["gain"] is None else f", gain {row['gain']:.2f}"
            interval = "" if spread is None else f" +/- {spread['half_width']:.1f}"
            panel_e = (
                f" (panel E: {activated[name]:.1f})" if rate is None and name in activated else ""
            )
            print(
                f"  {name:6} peak {row['peak_spikes']:5.2f} spikes at {row['peak_ms']:5.2f} ms, "
                f"extra per 100 neurons {row['extra_per_100_neurons']:5.1f}{interval}{panel_e}"
                f"{gain}, r {row['correlation_with_figure']:.2f}"
            )
        report[title] = {"thalamic_rate_hz": rate, "populations": rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
