"""The synaptic input of a projection, against closed forms and currents recorded by NEST."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neurovisnn.core import audit, pipeline
from neurovisnn.core.model import (
    Design,
    ModelError,
    Network,
    Population,
    Projection,
    Recording,
    Synapse,
)
from neurovisnn.core.scene import Scene
from neurovisnn.modules.circuit.derive import synaptic_input

FOLDER = Path(__file__).resolve().parent.parent / "references" / "synaptic_input"
PA = Synapse(tau_ms=2.0, unit="pA", delay_ms=1.5)


def _one_spike(step: int, n_steps: int = 40) -> np.ndarray:
    spikes = np.zeros((1, n_steps, 1), dtype=np.uint8)
    spikes[0, step, 0] = 1
    return spikes


def test_one_spike_gives_the_exponential_integrated_over_each_bin() -> None:
    # Step 3 of 1 ms ends at 4 ms; with the delay the input jumps to 10 at 5.5 ms.
    got = synaptic_input(_one_spike(3), 1.0, 2.0, mean_abs_weight=10.0, tau_ms=2.0, delay_ms=1.5)
    assert got[:2].tolist() == [0.0, 0.0]
    # Bin 4 to 6 ms: half a millisecond of decay; bin 6 to 8: from 0.5 to 2.5 ms after the jump.
    assert got[2] == pytest.approx(10.0 * 2.0 * (1 - np.exp(-0.25)) / 2.0, rel=1e-12)
    assert got[3] == pytest.approx(10.0 * 2.0 * (np.exp(-0.25) - np.exp(-1.25)) / 2.0, rel=1e-12)
    # All the charge is delivered: weight x tau.
    assert got.sum() * 2.0 == pytest.approx(20.0, rel=1e-6)


def test_a_steady_rate_gives_rate_times_size_times_weight_times_tau() -> None:
    spikes = np.ones((3, 400, 5), dtype=np.uint8)  # 5 cells at 1000 Hz
    got = synaptic_input(spikes, 1.0, 10.0, mean_abs_weight=0.2, tau_ms=4.0)
    assert got[-1] == pytest.approx(1000.0 * 5 * 0.2 * 0.004, rel=1e-9)


@pytest.mark.parametrize("delay", [0.0, 0.3, 0.7, 1.0, 2.1, 5.0, 1000.0])
def test_the_input_never_comes_before_the_spike_and_its_delay(delay: float) -> None:
    got = synaptic_input(_one_spike(4), 0.1, 0.1, mean_abs_weight=1.0, tau_ms=1.0, delay_ms=delay)
    arrival = 0.5 + delay
    ends = 0.1 * np.arange(1, 41)
    assert (got[ends <= arrival + 1e-9] < 1e-12).all()
    assert (got[ends > arrival + 1e-9] > 0).all()


def test_silence_and_wrong_arguments() -> None:
    silent = np.zeros((2, 10, 3), dtype=np.uint8)
    assert not synaptic_input(silent, 1.0, 5.0, mean_abs_weight=1.0, tau_ms=1.0).any()
    for wrong in (
        {"tau_ms": 0.0},
        {"delay_ms": -1.0},
        {"mean_abs_weight": -1.0},
        {"spike_phase": 1.5},
    ):
        with pytest.raises(ValueError, match="must be"):
            synaptic_input(silent, 1.0, 5.0, **{"mean_abs_weight": 1.0, "tau_ms": 1.0, **wrong})


@pytest.fixture
def compare(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(FOLDER))
    import compare as module

    yield module.compare
    sys.modules.pop("compare", None)


@pytest.mark.parametrize("bin_ms", [0.1, 5.0])
def test_the_currents_recorded_by_nest_are_found_again(compare, bin_ms: float) -> None:
    found = compare(FOLDER / "nest_currents.npz", bin_ms)["exact"]["projections"]
    assert len(found) == 4
    assert all(p["mean_recorded_pa"] > 1.0 and p["criterion_met"] for p in found.values())


def test_the_published_comparison_is_the_one_of_the_committed_file(compare) -> None:
    stored = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))["nest_currents.npz"]
    again = compare(FOLDER / "nest_currents.npz")["random"]["projections"]
    for key, result in stored["random"]["projections"].items():
        assert again[key]["rms_over_mean"] == pytest.approx(result["rms_over_mean"], rel=1e-9)
    # With so few neurons the random network misses its criterion, and the file says so.
    assert [r["criterion_met"] for r in stored["random"]["projections"].values()].count(False) == 3


def _network(**changes: object) -> Network:
    return Network.build(
        [Population("e", 4, "excitatory"), Population("i", 2, "inhibitory")],
        [
            Projection("e", "i", "excitatory", weight=3.0, synapse=PA),
            replace(
                Projection("i", "e", "inhibitory", weight=5.0, synapse=replace(PA, tau_ms=0.5)),
                **changes,
            ),
        ],
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"synapse": None}, "Without: i->e"),
        ({"synapse": replace(PA, unit="nS")}, "different units"),
        ({"synapse": replace(PA, tau_ms=0.0)}, "tau_ms must be > 0"),
        ({"synapse": replace(PA, delay_ms=float("nan"))}, "delay_ms must be >= 0"),
        ({"synapse": replace(PA, unit=" ")}, "unit must name"),
        ({"weight": None}, "needs the weight"),
        ({"nature": "plastic"}, "plastic projection cannot have a synapse"),
        ({"nature": "modulatory", "modulates": ("e", "i")}, "modulatory projection cannot"),
    ],
)
def test_a_synapse_that_gives_no_comparable_input_is_refused(changes: dict, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        _network(**changes)


def _recording(n_trials: int = 4) -> Recording:
    rng = np.random.default_rng(0)
    return Recording(
        1.0,
        {
            p: (rng.random((n_trials, 60, n)) < 0.1).astype(np.uint8)
            for p, n in (("e", 4), ("i", 2))
        },
    )


def test_the_audit_recomputes_the_inputs_and_sees_a_wrong_one() -> None:
    network, recording = _network(), _recording()
    timeline = pipeline.build_timeline(network, recording, Design(), 5.0)
    assert (timeline.drive_quantity, timeline.drive_unit) == ("synaptic_input", "pA")
    assert audit.check_inputs_against_spikes(network, recording, timeline) == []
    timeline.drives["e", "i"][4] *= 1.001
    problems = audit.check_inputs_against_spikes(network, recording, timeline)
    assert len(problems) == 1 and "e->i, bin 4" in problems[0]
    del timeline.drives["i", "e"]
    assert "no synaptic input" in audit.check_inputs_against_spikes(network, recording, timeline)[1]


def test_the_picture_and_the_numbers_name_the_synaptic_input(tmp_path: Path) -> None:
    network, recording = _network(), _recording()
    scene = Scene(title="t", bin_ms=5.0, slowdown=10.0)
    result = pipeline.render_all(network, recording, Design(), scene, tmp_path, video=False)
    assert result.audit_problems == []
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["audit"]["synaptic_inputs_recomputed_from_spikes"] == "pass"
    assert numbers["synaptic_input_unit"] == "pA" and "drive_proxy" not in numbers
    top = max(max(v) for v in numbers["synaptic_input"].values())
    assert f"at most {float(f'{top:.3g}'):g} pA" in (tmp_path / "still.svg").read_text(
        encoding="utf-8"
    )
    # The diagram at rest has no beads to explain.
    assert "beads" not in (tmp_path / "network.svg").read_text(encoding="utf-8")


def test_conditions_share_the_inputs_and_a_cut_network_keeps_their_name(tmp_path: Path) -> None:
    network, recording = _network(), _recording()
    cut = dict.fromkeys([("e", "i"), ("i", "e")], 0.0)
    design = Design(conditions=["cut", "cut", "full", "full"], weight_factors={"cut": cut})
    scene = Scene(title="t", narrative="R2", conditions=["cut", "full"], bin_ms=5.0, slowdown=10.0)
    result = pipeline.render_all(network, recording, design, scene, tmp_path, video=False)
    assert result.audit_problems == []
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["audit"]["synaptic_inputs_recomputed_from_spikes"] == "pass"
    assert [set(c["synaptic_input"]) for c in numbers["conditions"]] == [set(), {"e->i", "i->e"}]
    assert "pA" in (tmp_path / "still.svg").read_text(encoding="utf-8")


def test_the_phase_moves_a_spike_inside_its_step() -> None:
    # A spike in the middle of step 4 of 1 ms acts at 4.5 ms: as step 8 of 0.5 ms, at its end.
    middle = synaptic_input(
        _one_spike(4), 1.0, 1.0, mean_abs_weight=1.0, tau_ms=2.0, delay_ms=0.3, spike_phase=0.5
    )
    fine = synaptic_input(
        _one_spike(8, 80), 0.5, 1.0, mean_abs_weight=1.0, tau_ms=2.0, delay_ms=0.3
    )
    assert middle == pytest.approx(fine, rel=1e-12)
    start = synaptic_input(_one_spike(4), 1.0, 1.0, mean_abs_weight=1.0, tau_ms=2.0, spike_phase=0)
    end = synaptic_input(_one_spike(3), 1.0, 1.0, mean_abs_weight=1.0, tau_ms=2.0)
    assert start == pytest.approx(end, rel=1e-12)


def test_rounded_spike_times_are_best_placed_in_the_middle_of_their_step() -> None:
    """Against the closed form on the times before they were rounded."""
    times = np.random.default_rng(0).normal(30.0, 5.0, 20000)  # a volley, no edge on the grid
    tau, edges = 0.5, np.arange(61.0)
    exact = np.zeros(60)
    for t in times:
        exact += tau * np.diff(-np.expm1(-np.maximum(edges - t, 0.0) / tau))
    spikes = np.zeros((1, 60, times.size), dtype=np.uint8)
    spikes[0, np.floor(times).astype(int), np.arange(times.size)] = 1
    error = {
        phase: np.abs(
            synaptic_input(spikes, 1.0, 1.0, mean_abs_weight=1.0, tau_ms=tau, spike_phase=phase)
            - exact
        ).max()
        / exact.max()
        for phase in (0.0, 0.5, 1.0)
    }
    assert error[0.5] < min(error[0.0], error[1.0])
    assert error[0.5] < 0.02  # measured: 0.019, against 0.057 and 0.089 at the two ends


def test_adapters_and_conditions_keep_the_phase() -> None:
    from neurovisnn.core.conditions import split_recording
    from neurovisnn.io.spike_times import recording_from_spike_times

    recording = recording_from_spike_times({"e": [[[1.2]], [[3.4]]]}, dt_ms=1.0, duration_ms=5.0)
    assert recording.spike_phase == 0.5
    parts = split_recording(recording, Design(conditions=["a", "b"]), ["a", "b"])
    assert {p.spike_phase for p in parts.values()} == {0.5}
    assert "spike_phase" in replace(recording, spike_phase=2.0).problems()[0]
    network = _network()
    half = replace(_recording(), spike_phase=0.5)
    timeline = pipeline.build_timeline(network, half, Design(), 5.0)
    assert audit.check_inputs_against_spikes(network, half, timeline) == []
    # The audit reads the phase too: the same inputs are wrong for spikes at the end of a step.
    assert audit.check_inputs_against_spikes(network, replace(half, spike_phase=1.0), timeline)
