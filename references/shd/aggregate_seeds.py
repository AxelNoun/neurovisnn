"""Aggregate the test accuracies of the seeds of the SHD reference network.

Consumes: ``references/shd/results/seed_<n>.json`` (written by
``train_srnn.py``, never modified here), for every ``<n>`` that is present.
Produces: ``references/shd/results/summary.json``: one line per seed (test
accuracy, number of correct answers, kept epoch), then the mean, the sample
standard deviation, a 95 % confidence interval of the mean, the difference
with the article and, with the ten expected seeds only, the verdict on the
threshold fixed in advance (``docs/gouvernance/DECISIONS.md``, D027).
Working hypothesis: the seeds are independent runs of one training procedure
and their test accuracies are draws from one roughly normal distribution. The
analysis below was fixed on 8 December 2026, when four of the ten seeds were
finished (D030).

What is computed, and why:

* mean and standard deviation with ``n - 1`` in the denominator;
* a Student interval of the mean, ``mean ± t(0.975, n - 1) * sd / sqrt(n)``.
  It is exact for normal draws and the usual choice for a handful of runs, but
  with ``n = 10`` normality cannot be checked: a normality test has almost no
  power at that size. The interval says how well these seeds pin down the mean
  accuracy of the procedure on this one test file; it says nothing about
  another test file;
* a percentile bootstrap interval of the mean, as a check that does not
  assume a distribution. It is given next to the Student interval and decides
  nothing: with ten values a percentile bootstrap is known to be too narrow;
* the difference between the mean and the 71.4 % of Cramer et al. (2022),
  Table 1. No test against the article is made: it gives a mean and a
  standard deviation of 10 experiments, without the individual values and
  without saying which denominator the standard deviation uses;
* the verdict of D027: is the mean within 71.4 ± 3.8 % (bounds included)? It
  is decided on exact fractions, not on rounded numbers.

A verdict is given only when the seeds 0 to 9 are all there. With fewer seeds
the summary is marked provisional and has no verdict. The script refuses to
compute anything (status ``refused``, exit code 1) when the files do not come
from one complete, identical procedure: different sha256 of ``train_srnn.py``
or of ``hparams.toml``, a run shorter than the number of epochs of the
hyperparameter file, a file whose seed does not match its name, a seed outside
0 to 9, or counts that do not agree with each other.

Not part of the installed package. Standard library only. Run from the root of
the repository:

    python references/shd/aggregate_seeds.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS_DIR = HERE / "results"
SUMMARY_NAME = "summary.json"

EXPECTED_SEEDS = tuple(range(10))  # D027: ten seeds, 0 to 9
EXPECTED_EPOCHS = 200  # D027, [not_in_the_article] n_epochs
# Cramer et al. (2022), Table 1, recurrent network on SHD: 71.4 ± 1.9 %.
REFERENCE_MEAN = Fraction(714, 1000)
REFERENCE_SD = Fraction(19, 1000)
REFERENCE_N = 10
# D027: two standard deviations of the article on each side.
TOLERANCE = Fraction(38, 1000)
CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLES = 100_000
BOOTSTRAP_SEED = 20261208
# Files whose sha256 each result records, with the key used in the result.
HASHED_FILES = {"train_srnn.py": HERE / "train_srnn.py", "hparams": HERE / "hparams.toml"}

_SEED_FILE = re.compile(r"^seed_(\d+)\.json$")
_SIMPSON_INTERVALS = 2_000  # even; the tests check the quantiles to 1e-6


def _student_pdf(x: float, df: int) -> float:
    log_norm = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    return math.exp(log_norm - (df + 1) / 2 * math.log1p(x * x / df))


def _student_cdf(x: float, df: int) -> float:
    """P(T <= x) for x >= 0, by Simpson's rule on the density from 0 to x."""
    h = x / _SIMPSON_INTERVALS
    total = _student_pdf(0.0, df) + _student_pdf(x, df)
    for k in range(1, _SIMPSON_INTERVALS):
        total += (4 if k % 2 else 2) * _student_pdf(k * h, df)
    return 0.5 + total * h / 3


def student_t_quantile(p: float, df: int) -> float:
    """Quantile ``p`` (0.5 < p < 1) of Student's distribution with ``df`` degrees of freedom.

    Found by bisection on the distribution function, so that the script needs
    no dependency. Checked in the tests against the closed forms that exist for
    1 and 2 degrees of freedom and against the usual table.
    """
    if not 0.5 < p < 1:
        raise ValueError(f"p must be between 0.5 and 1 (excluded), got {p!r}")
    if not (isinstance(df, int) and df >= 1):
        raise ValueError(f"df must be an integer >= 1, got {df!r}")
    low, high = 0.0, 1.0
    while _student_cdf(high, df) < p:
        low, high = high, 2 * high
    for _ in range(60):
        middle = (low + high) / 2
        if _student_cdf(middle, df) < p:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def sample_sd(values: list[float]) -> float | None:
    """Standard deviation with ``n - 1`` in the denominator; ``None`` under two values."""
    return statistics.stdev(values) if len(values) >= 2 else None


def student_interval(values: list[float], confidence: float = CONFIDENCE) -> dict | None:
    """Student interval of the mean; ``None`` under two values."""
    n = len(values)
    if n < 2:
        return None
    t = student_t_quantile(0.5 + confidence / 2, n - 1)
    half = t * statistics.stdev(values) / math.sqrt(n)
    mean = statistics.fmean(values)
    return {"low": mean - half, "high": mean + half, "t": t, "df": n - 1}


def bootstrap_interval(
    values: list[float],
    confidence: float = CONFIDENCE,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict | None:
    """Percentile bootstrap interval of the mean; ``None`` under two values.

    The bounds are order statistics of the resampled means (no interpolation):
    the smallest value with at least ``(1 - confidence) / 2`` of the means at
    or under it, and the same from the top.
    """
    n = len(values)
    if n < 2:
        return None
    rng = random.Random(seed)
    means = sorted(
        math.fsum(values[int(rng.random() * n)] for _ in range(n)) / n for _ in range(n_resamples)
    )
    tail = (1 - confidence) / 2
    k = max(math.ceil(tail * n_resamples), 1)
    return {
        "low": means[k - 1],
        "high": means[n_resamples - k],
        "n_resamples": n_resamples,
        "seed": seed,
    }


def read_runs(results_dir: Path) -> tuple[dict[int, dict], list[str], list[str]]:
    """The result files of a directory: content by seed, files left aside, problems."""
    runs: dict[int, dict] = {}
    ignored: list[str] = []
    problems: list[str] = []
    for path in sorted(results_dir.glob("seed_*.json")):
        match = _SEED_FILE.match(path.name)
        if match is None:  # a trial run written with --tag
            ignored.append(path.name)
            continue
        try:
            runs[int(match.group(1))] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"{path.name}: cannot be read ({exc})")
    return runs, ignored, problems


def problems_of(runs: dict[int, dict]) -> list[str]:
    """Everything that forbids aggregating these runs; empty when they can be."""
    out: list[str] = []
    seen: dict[str, set] = {"train_srnn.py": set(), "hparams": set(), "n": set()}
    for seed in sorted(runs):
        run, name = runs[seed], f"seed_{seed}.json"
        try:
            if seed not in EXPECTED_SEEDS:
                out.append(f"{name}: seed {seed} is not one of the expected seeds 0 to 9")
            if run["seed"] != seed:
                out.append(f"{name}: the file says seed {run['seed']}")
            planned = run["hparams"]["not_in_the_article"]["n_epochs"]
            done = (run["n_epochs_run"], len(run["epochs"]))
            if planned != EXPECTED_EPOCHS or done != (planned, planned):
                out.append(
                    f"{name}: {done[0]} epochs run, {done[1]} in the log, {planned} in the "
                    f"hyperparameters; {EXPECTED_EPOCHS} expected everywhere"
                )
            if run["n_epochs_overridden"]:
                out.append(f"{name}: the number of epochs was overridden on the command line")
            test = run["test"]
            n_correct, n = test["n_correct"], test["n"]
            if not (isinstance(n, int) and isinstance(n_correct, int) and 0 <= n_correct <= n > 0):
                out.append(f"{name}: {n_correct!r} correct answers out of {n!r}")
            elif not math.isclose(test["accuracy"], n_correct / n, rel_tol=0, abs_tol=1e-12):
                out.append(f"{name}: accuracy {test['accuracy']!r} is not {n_correct}/{n}")
            if not 1 <= run["kept_epoch"] <= planned:
                out.append(f"{name}: kept epoch {run['kept_epoch']!r} is outside the run")
            ref = run["reference"]
            stated = (ref["test_accuracy_mean"], ref["test_accuracy_sd"], ref["n_experiments"])
            if stated != (float(REFERENCE_MEAN), float(REFERENCE_SD), REFERENCE_N):
                out.append(f"{name}: the reference written in the file is {stated}")
            seen["n"].add(n)
            for key in HASHED_FILES:
                seen[key].add(run["sha256"][key])
        except (KeyError, TypeError) as exc:
            out.append(f"{name}: field missing or of the wrong type ({exc!r})")
    for key, label in (
        ("train_srnn.py", "sha256 of train_srnn.py"),
        ("hparams", "sha256 of hparams.toml"),
        ("n", "number of test recordings"),
    ):
        if len(seen[key]) > 1:
            out.append(
                f"the runs do not share one {label}: " + ", ".join(sorted(map(str, seen[key])))
            )
    return out


def summarise(runs: dict[int, dict], ignored: list[str] | None = None) -> dict:
    """The summary of the runs: refused, provisional or final."""
    summary: dict = {
        "script": "references/shd/aggregate_seeds.py",
        "analysis_fixed_in": "docs/gouvernance/DECISIONS.md, D027 (threshold) and D030 (analysis)",
        "expected_seeds": list(EXPECTED_SEEDS),
        "seeds_present": sorted(runs),
        "seeds_missing": [s for s in EXPECTED_SEEDS if s not in runs],
        "ignored_files": list(ignored or []),
    }
    problems = problems_of(runs)
    if not runs:
        problems.append("no seed_<n>.json file was found")
    if problems:
        return summary | {"status": "refused", "problems": problems}

    seeds = sorted(runs)
    accuracies = [runs[s]["test"]["n_correct"] / runs[s]["test"]["n"] for s in seeds]
    # Exact: the verdict must not depend on how a float is rounded.
    exact_mean = sum(
        Fraction(runs[s]["test"]["n_correct"], runs[s]["test"]["n"]) for s in seeds
    ) / len(seeds)
    mean = statistics.fmean(accuracies)
    complete = seeds == list(EXPECTED_SEEDS)
    first = runs[seeds[0]]
    summary |= {
        "status": "final" if complete else "provisional",
        "sha256": {
            key: {
                "in_the_results": first["sha256"][key],
                # For information: the scripts may change after the ten runs.
                "same_as_the_file_today": (
                    hashlib.sha256(path.read_bytes()).hexdigest() == first["sha256"][key]
                    if path.is_file()
                    else None
                ),
            }
            for key, path in HASHED_FILES.items()
        },
        "n_test": first["test"]["n"],
        "per_seed": [
            {
                "seed": s,
                "test_accuracy": runs[s]["test"]["n_correct"] / runs[s]["test"]["n"],
                "n_correct": runs[s]["test"]["n_correct"],
                "kept_epoch": runs[s]["kept_epoch"],
            }
            for s in seeds
        ],
        "n_seeds": len(seeds),
        "mean": mean,
        "sd_sample": sample_sd(accuracies),
        "confidence": CONFIDENCE,
        "student_interval_of_the_mean": student_interval(accuracies),
        "bootstrap_percentile_interval_of_the_mean": bootstrap_interval(accuracies),
        "reference": {
            "article": "Cramer et al. (2022), doi:10.1109/TNNLS.2020.3044364, Table 1",
            "mean": float(REFERENCE_MEAN),
            "sd": float(REFERENCE_SD),
            "n_experiments": REFERENCE_N,
        },
        "mean_minus_reference": float(exact_mean - REFERENCE_MEAN),
        "notes": [
            "The Student interval assumes roughly normal accuracies across seeds; "
            f"n = {len(seeds)} is too small to check it.",
            "The percentile bootstrap interval assumes no distribution but is too "
            "narrow with so few values; it is a check, not the reported interval.",
            "No test against the article: it gives a mean and a standard deviation "
            "of 10 experiments, not the individual values.",
            f"All seeds are tested on the same {first['test']['n']} recordings: the intervals are "
            "about the training procedure, not about another test set.",
        ],
    }
    if complete:
        low, high = REFERENCE_MEAN - TOLERANCE, REFERENCE_MEAN + TOLERANCE
        summary["criterion_D027"] = {
            "rule": "mean of the ten seeds within 71.4 ± 3.8 %, bounds included",
            "low": float(low),
            "high": float(high),
            "mean_within": low <= exact_mean <= high,
        }
    else:
        summary["criterion_D027"] = None
        summary["notes"].insert(
            0,
            f"Provisional: {len(seeds)} of {len(EXPECTED_SEEDS)} seeds. "
            "No verdict on D027 before the ten are there.",
        )
    return summary


def report(summary: dict) -> str:
    """The summary as a few lines of plain ASCII."""
    lines = [f"status: {summary['status']}"]
    if summary["status"] == "refused":
        return "\n".join(lines + [f"  - {p}" for p in summary["problems"]])
    for row in summary["per_seed"]:
        lines.append(
            f"seed {row['seed']}: {100 * row['test_accuracy']:.2f} % "
            f"({row['n_correct']}/{summary['n_test']}), epoch {row['kept_epoch']}"
        )
    lines.append(f"n = {summary['n_seeds']}, mean {100 * summary['mean']:.2f} %")
    if summary["sd_sample"] is not None:
        student = summary["student_interval_of_the_mean"]
        boot = summary["bootstrap_percentile_interval_of_the_mean"]
        lines += [
            f"sample sd {100 * summary['sd_sample']:.2f} points",
            f"95 % Student interval of the mean: {100 * student['low']:.2f} to "
            f"{100 * student['high']:.2f} % (t = {student['t']:.4f}, df = {student['df']})",
            f"95 % percentile bootstrap interval: {100 * boot['low']:.2f} to "
            f"{100 * boot['high']:.2f} % ({boot['n_resamples']} resamples)",
        ]
    lines.append(
        f"mean minus the article (71.4 %): {100 * summary['mean_minus_reference']:+.2f} points"
    )
    verdict = summary["criterion_D027"]
    if verdict is None:
        missing = ", ".join(map(str, summary["seeds_missing"]))
        lines.append(f"no verdict on D027: seeds missing ({missing})")
    else:
        inside = "inside" if verdict["mean_within"] else "OUTSIDE"
        low, high = 100 * verdict["low"], 100 * verdict["high"]
        lines.append(f"D027: the mean is {inside} {low:.1f} to {high:.1f} %")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output", type=Path, help=f"default: <results>/{SUMMARY_NAME}")
    args = parser.parse_args()
    output = args.output or args.results / SUMMARY_NAME

    runs, ignored, unreadable = read_runs(args.results)
    summary = summarise(runs, ignored)
    if unreadable:
        summary = {
            key: summary[key]
            for key in ("script", "analysis_fixed_in", "expected_seeds", "ignored_files")
        } | {
            "seeds_present": summary["seeds_present"],
            "seeds_missing": summary["seeds_missing"],
            "status": "refused",
            "problems": unreadable + summary.get("problems", []),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Bytes, not text: the file must end with LF on every system.
    output.write_bytes((json.dumps(summary, indent=1) + "\n").encode("utf-8"))
    print(report(summary))
    resolved = output.resolve()
    shown = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else output
    print(f"wrote {shown}")
    return 1 if summary["status"] == "refused" else 0


if __name__ == "__main__":
    sys.exit(main())
