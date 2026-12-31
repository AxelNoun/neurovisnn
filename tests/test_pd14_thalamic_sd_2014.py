"""The weight spread of the authors' first public code: rule fixed before the runs (D068)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

PD14 = Path(__file__).resolve().parents[1] / "references" / "pd14"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("thalamic_sd_2014", PD14 / "thalamic_sd_2014.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(name: str) -> dict:
    return json.loads((PD14 / "results" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("low", "high", "gaps", "expected"),
    [
        (4, 7, [(0.4, 0.6), (0.5, 0.6)], "compatible with the figure"),
        (8, 20, [(0.4, 0.6), (0.5, 0.6)], "discarded"),  # the interval misses the figure
        (4, 7, [(0.4, 0.6), (0.6, 0.6)], "discarded"),  # one gap does not decrease
    ],
)
def test_both_conditions_are_needed(script, low, high, gaps, expected):
    assert script.verdict(low, high, 5.5, gaps) == expected


def test_a_missing_run_is_refused(script):
    with pytest.raises(SystemExit, match="not found"):
        script.summarise(read("figure_10_networks"), read("figure_10_networks"))


def test_the_committed_summary_follows_from_the_committed_figures(script):
    reference, changed, summary = map(
        read, ("figure_10_networks", "figure_10_sd_2014", "thalamic_sd_2014")
    )
    assert reference["Figure 10"] == changed["Figure 10"]
    again = script.summarise(reference, changed)
    assert again["verdict"] == summary["verdict"]
    for old, new in zip(summary["gaps"], again["gaps"], strict=True):
        assert new == pytest.approx(old)
    for name, row in summary["populations"].items():
        new = again["populations"][name]
        assert (new["mean"], new["low"], new["high"]) == pytest.approx(
            (row["mean"], row["low"], row["high"])
        )
