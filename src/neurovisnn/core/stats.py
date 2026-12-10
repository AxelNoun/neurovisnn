"""Spread of a mean over trials: standard deviation and two intervals of the mean.

NumPy only. Two intervals are given because they rest on different assumptions:

* the Student interval, ``mean +/- t(1 - alpha / 2, n - 1) * sd / sqrt(n)``,
  assumes independent trials whose values are roughly normal. A spike count in
  a short bin is a small whole number, so with few trials and low rates the
  assumption is only approximate;
* the percentile bootstrap interval resamples the trials and assumes no
  distribution, but is known to be too narrow with few trials.

Both are computed bin by bin. They are pointwise: over many bins some intervals
miss the true mean by construction, and nothing here corrects for that. Neither
is a test of a difference between two conditions.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["bootstrap_interval", "mean_interval", "student_t_quantile"]

CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0
_SIMPSON_INTERVALS = 2000


def _student_pdf(x: float, df: int) -> float:
    log = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    return math.exp(log - (df + 1) / 2 * math.log1p(x * x / df))


def _student_cdf(x: float, df: int) -> float:
    """P(T <= x) for x >= 0, by Simpson's rule on the density between 0 and x."""
    h = x / _SIMPSON_INTERVALS
    total = _student_pdf(0.0, df) + _student_pdf(x, df)
    for k in range(1, _SIMPSON_INTERVALS):
        total += (4 if k % 2 else 2) * _student_pdf(k * h, df)
    return 0.5 + total * h / 3


def student_t_quantile(p: float, df: int) -> float:
    """Quantile ``p`` (0.5 < p < 1) of Student's distribution with ``df`` degrees of freedom."""
    if not 0.5 < p < 1 or df < 1:
        raise ValueError(f"need 0.5 < p < 1 and df >= 1, got p={p!r}, df={df!r}")
    low, high = 0.0, 2.0
    while _student_cdf(high, df) < p:
        low, high = high, 2 * high
    for _ in range(60):
        middle = (low + high) / 2
        if _student_cdf(middle, df) < p:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def mean_interval(values: np.ndarray, confidence: float = CONFIDENCE) -> dict | None:
    """Mean, sample standard deviation and Student interval of the mean over the first axis.

    ``values`` has one row per trial. Returns ``None`` with fewer than two
    trials: one trial says nothing about the spread. ``half_width`` is what is
    added to and taken from the mean to get the interval.
    """
    arr = np.asarray(values, dtype=float)
    n = arr.shape[0]
    if n < 2:
        return None
    t = student_t_quantile(0.5 + confidence / 2, n - 1)
    sd = arr.std(axis=0, ddof=1)
    return {
        "n": n,
        "df": n - 1,
        "t": t,
        "confidence": confidence,
        "mean": arr.mean(axis=0),
        "sd": sd,
        "half_width": t * sd / math.sqrt(n),
    }


def bootstrap_interval(
    values: np.ndarray,
    confidence: float = CONFIDENCE,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict | None:
    """Percentile bootstrap interval of the mean over the first axis; ``None`` under two trials.

    Whole trials are resampled with replacement, so that all the bins of a
    trial stay together. The same seed gives the same interval.
    """
    arr = np.asarray(values, dtype=float)
    n = arr.shape[0]
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n, size=(n_resamples, n))
    # How many times each trial is drawn in each resample, then the mean of each resample.
    weights = np.zeros((n_resamples, n))
    np.add.at(weights, (np.arange(n_resamples)[:, None], picks), 1.0)
    means = np.tensordot(weights, arr, axes=(1, 0)) / n
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail], axis=0)
    return {
        "confidence": confidence,
        "n_resamples": n_resamples,
        "seed": seed,
        "low": low,
        "high": high,
    }
