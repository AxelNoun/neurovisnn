"""The search for the cause of the strong response of L2/3e: gap, sums, rates and verdict."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

PD14 = Path(__file__).resolve().parents[1] / "references" / "pd14"
REFERENCE = "thalamic_scale1_seed1_connectivity_4_decimals_authors_parameters_thalamic_120_hz"


@pytest.fixture(scope="module")
def cause():
    spec = importlib.util.spec_from_file_location("thalamic_cause", PD14 / "thalamic_cause.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_gap_counts_too_much_and_too_little_alike(cause):
    assert cause.gap({"a": 2.0, "b": 0.5}, {"a": 1.0, "b": 1.0}) == pytest.approx(math.log(2))
    assert cause.gap({"a": 1.0}, {"a": 1.0}) == 0


def test_a_population_that_does_not_respond_has_no_gap_and_is_discarded(cause):
    assert cause.gap({"a": 0.0}, {"a": 1.0}) is None
    assert "discarded" in cause.verdict(None, 0.5)


def test_only_a_smaller_gap_goes_on(cause):
    assert "to be confirmed" in cause.verdict(0.4, 0.5)
    assert "discarded" in cause.verdict(0.5, 0.5)


def test_the_sums_move_the_figure_earlier(cause):
    time = cause.figure_10.bin_centres()
    # One spike in the bin centred on 5.25 ms, on a base of 2 spikes per bin.
    curve = np.where(time == 5.25, 3.0, 2.0)
    assert cause.sums(curve, 100) == pytest.approx({"5": 0.0, "10": 1.0})
    assert cause.sums(curve, 100, late_ms=1.0) == pytest.approx({"5": 1.0, "10": 1.0})


def test_the_rates_before_the_pulse_leave_the_response_out(cause, tmp_path):
    info = {
        "parameters": {"thalamic": {"interval_ms": 1000.0, "onset_ms": 500.0}},
        "resolution_ms": 0.1,
        "onsets_ms": [500.0, 1500.0],
        "sizes": dict.fromkeys(cause.figure_10.RECORDED, 2),
    }
    # Three spikes before a pulse, two from the onset on; 2 neurons during 2 x 0.5 s.
    steps = {f"step:{n}": np.array([0, 4999, 5000, 9999, 10000]) for n in info["sizes"]}
    np.savez(tmp_path / "run.npz", info=json.dumps(info), **steps)
    assert set(cause.rates_before(tmp_path / "run.npz").values()) == {1.5}


def test_the_committed_summary_is_consistent(cause):
    text = (PD14 / "results" / "thalamic_cause.json").read_text(encoding="utf-8")
    summary = json.loads(text)
    figure, runs = summary["figure_10b"]["extra_per_100_neurons"], summary["runs"]
    for run in runs.values():
        assert run["gap"] == pytest.approx(cause.gap(run["extra_per_100_neurons"], figure))
    variants = {name: run for name, run in runs.items() if "verdict" in run}
    assert set(variants) == {
        f"{REFERENCE}_l4e_to_l23e_not_doubled",
        REFERENCE.replace("120_hz", "60_hz"),
    }
    for run in variants.values():
        assert run["verdict"] == cause.verdict(run["gap"], runs[REFERENCE]["gap"])


def test_the_reference_and_the_networks_are_those_already_reported():
    def read(name):
        return json.loads((PD14 / "results" / f"{name}.json").read_text(encoding="utf-8"))

    runs = read("thalamic_cause")["runs"]
    before = read("figure_10_networks") | read("figure_10_inm6")
    shared = set(runs) & set(before)
    assert len(shared) == 7
    for title in shared:
        for name, value in runs[title]["extra_per_100_neurons"].items():
            expected = before[title]["populations"][name]["extra_per_100_neurons"]
            assert value == pytest.approx(expected)
