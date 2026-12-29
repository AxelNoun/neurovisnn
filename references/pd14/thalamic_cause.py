"""Where does the excess of L2/3e come from, and does an undoubled weight explain it?

Consumes: the PDF of the article (see ``compare_figure_10.py``), the run of seed 1 with the
authors' parameters at 120 Hz (reference), the runs that change one setting of it
(``--variants``), and other networks of the reference settings (``--networks``).
Produces: a JSON file (``--output``) and a table on the screen. For every run: the extra spikes
per 100 neurons of the eight populations, the rates before the pulse, the sum of the response
up to 5 and 10 ms, and the gap to Figure 10B, which is the mean over the eight populations of
the absolute logarithm of the ratio of our extra spikes to those of the figure.
Working hypothesis: the figure is 1 ms late on our time axis, as if it counted time from the
start of the generator, whose spikes reach the thalamus after 1 ms. This was deduced from L4e
after seeing the curves. It only affects the sums up to 5 and 10 ms, not the gap.

The gap and the rule were fixed on 29 December 2026, before the runs of the variants
(docs/gouvernance/DECISIONS.md, D067): a hypothesis that does not reduce the gap on seed 1 is
discarded; one that does goes on to seeds 2, 3 and 4. The rest is exploratory.

    python references/pd14/thalamic_cause.py ARTICLE.pdf SEED1.npz --variants A.npz B.npz \
        --networks C.npz D.npz --output references/pd14/results/thalamic_cause.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_figure_10 as figure_10

FIGURE_LATE_MS = 1.0
UP_TO_MS = (5.0, 10.0)


def extra(curve: np.ndarray, recorded: int) -> float:
    return 100 * figure_10.describe(curve)["extra_spikes"] / recorded


def gap(run: dict[str, float], figure: dict[str, float]) -> float | None:
    """Mean absolute logarithm of the ratios; None when a response is not positive."""
    if min(run[name] for name in figure) <= 0:
        return None
    return float(np.mean([abs(math.log(run[name] / figure[name])) for name in figure]))


def sums(curve: np.ndarray, recorded: int, late_ms: float = 0.0) -> dict[str, float]:
    """Extra spikes per 100 neurons from 0 to each limit, on our time axis."""
    time = figure_10.bin_centres()
    above = 100 * (curve - curve[time < 0].mean()) / recorded
    time = time - late_ms
    return {f"{end:g}": float(above[(time > 0) & (time < end)].sum()) for end in UP_TO_MS}


def rates_before(path: Path) -> dict[str, float]:
    """Mean rate of each population before the pulses, in spikes per second."""
    with np.load(path) as data:
        info = json.loads(str(data["info"]))
        pulse, h = info["parameters"]["thalamic"], info["resolution_ms"]
        per_trial, onset = round(pulse["interval_ms"] / h), round(pulse["onset_ms"] / h)
        seconds = len(info["onsets_ms"]) * pulse["onset_ms"] / 1000
        return {
            name: float(
                np.count_nonzero(data[f"step:{name}"] % per_trial < onset)
                / (info["sizes"][name] * seconds)
            )
            for name in figure_10.RECORDED
        }


def verdict(variant: float | None, reference: float) -> str:
    if variant is not None and variant < reference:
        return "reduces the gap: to be confirmed on seeds 2, 3 and 4"
    return "does not reduce the gap: discarded"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--variants", type=Path, nargs="+", default=[])
    parser.add_argument("--networks", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    curves = figure_10.figure_curves(args.pdf)
    recorded = figure_10.RECORDED
    figure = {name: extra(curves[name], n) for name, n in recorded.items()}
    out = {
        "figure_late_ms": FIGURE_LATE_MS,
        "figure_10b": {
            "extra_per_100_neurons": figure,
            "sums_up_to_ms": {n: sums(curves[n], k, FIGURE_LATE_MS) for n, k in recorded.items()},
        },
        "runs": {},
    }
    for path in (args.reference, *args.variants, *args.networks):
        _, counts, _ = figure_10.run_curves(path)
        means = {name: counts[name].mean(0) for name in recorded}
        values = {name: extra(means[name], n) for name, n in recorded.items()}
        row = {
            "extra_per_100_neurons": values,
            "rates_before_hz": rates_before(path),
            "sums_up_to_ms": {name: sums(means[name], n) for name, n in recorded.items()},
            "gap": gap(values, figure),
        }
        if path in args.variants:
            row["verdict"] = verdict(row["gap"], out["runs"][args.reference.stem]["gap"])
        out["runs"][path.stem] = row
        shown = "not defined" if row["gap"] is None else f"{row['gap']:.3f}"
        print(f"{path.stem}\n  gap {shown} {row.get('verdict', '')}")
        for name in ("L4e", "L2/3e"):
            ours, theirs = (r["sums_up_to_ms"][name] for r in (row, out["figure_10b"]))
            print(
                f"  {name:6} extra {values[name]:6.2f} (figure {figure[name]:.2f}), before "
                f"{row['rates_before_hz'][name]:.3f} Hz, up to "
                + ", ".join(f"{t} ms {ours[t]:.2f} ({theirs[t]:.2f})" for t in ours)
            )
    if args.output:
        text = json.dumps(out, indent=2) + "\n"
        args.output.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
