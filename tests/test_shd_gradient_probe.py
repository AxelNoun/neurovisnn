"""Gradient probe of the SHD reference network (``references/shd/gradient_probe.py``).

Outside the package: loaded from its file, on a network of a few units on the
processor. No test reads the data set.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("h5py")

HERE = Path(__file__).resolve().parent.parent / "references" / "shd"
if not (HERE / "gradient_probe.py").is_file():  # a source distribution has no references/
    pytest.skip("references/shd is not in this tree", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("gradient_probe", HERE / "gradient_probe.py")
assert _spec is not None and _spec.loader is not None
probe = importlib.util.module_from_spec(_spec)
sys.modules["gradient_probe"] = probe
_spec.loader.exec_module(probe)
srnn = probe.srnn

N_IN, N_HID, N_OUT, N_STEPS, BATCH = 5, 4, 3, 12, 6
DYNAMICS = {"kappa": 0.8, "lam": 0.9, "beta": 40.0, "detach_reset": True}
TRAINING = {
    "reg_lower_strength": 100.0,
    "reg_lower_threshold": 0.01,
    "reg_upper_strength": 0.06,
    "reg_upper_threshold": 100.0,
}


def _case(seed: int = 0, scale: float = 6.0):
    """A small network with weights large enough to spike, and a batch of random input."""
    generator = torch.Generator().manual_seed(seed)

    def weight(rows: int, cols: int) -> torch.Tensor:
        w = (torch.rand((rows, cols), generator=generator) * 2 - 1) * scale / rows**0.5
        return w.to(torch.float64).requires_grad_()

    weights = {
        "w_in": weight(N_IN, N_HID),
        "v_rec": weight(N_HID, N_HID),
        "w_out": weight(N_HID, N_OUT),
    }
    rng = np.random.default_rng(seed)
    dense = rng.random((BATCH, N_STEPS, N_IN)) < 0.4
    rows, steps, channels = np.nonzero(dense)
    x = srnn.InputBatch(
        rows=torch.from_numpy(rows),
        steps=torch.from_numpy(steps),
        channels=torch.from_numpy(channels),
        n_recordings=BATCH,
        n_steps=N_STEPS,
        n_inputs=N_IN,
    )
    labels = torch.from_numpy(rng.integers(0, N_OUT, BATCH))
    return weights, x, labels


@pytest.fixture(autouse=True)
def _double_precision():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


def test_the_second_loop_is_the_forward_pass_of_training() -> None:
    weights, x, _ = _case()
    expected_readout, expected_spikes = srnn.forward(weights, x, **DYNAMICS)
    zeros = torch.zeros((BATCH, N_STEPS, N_HID))
    readout, spikes = probe.forward_with_offsets(weights, x, zeros, **DYNAMICS)
    assert spikes.sum() > 0, "the case must spike, or the comparison shows nothing"
    assert torch.equal(spikes, expected_spikes) and torch.equal(readout, expected_readout)


def test_the_last_step_has_the_gradient_computed_by_hand() -> None:
    # The potential of the last step only decides the spikes of the last step,
    # and those reach the loss through the two penalties alone: the readout of
    # every step was taken before them. So, for recording b and unit i,
    #   dL/dmem = surrogate'(mem - 1) * (lower + upper), with
    #   lower = s_l / (B + N) * 2 * max(share_bi - theta_l, 0) / T
    #   upper = s_u / B * 2 * max(count_b / N - theta_u, 0) / N
    weights, x, labels = _case()
    training = {**TRAINING, "reg_upper_threshold": 0.5}  # low enough for the term to act
    norms = probe.membrane_gradient_norms(weights, x, labels, training, DYNAMICS)
    assert norms.shape == (N_STEPS,) and np.isfinite(norms).all()

    with torch.no_grad():
        _, spikes = srnn.forward(weights, x, **DYNAMICS)
        # Membrane potential of the last step, by a direct loop on the equations.
        drive = x.dense(0, N_STEPS) @ weights["w_in"]
        syn = torch.zeros((BATCH, N_HID))
        mem = torch.zeros((BATCH, N_HID))
        for n in range(N_STEPS - 1):
            spk = (mem > 1.0).to(mem.dtype)
            mem, syn = (
                DYNAMICS["lam"] * mem * (1 - spk) + (1 - DYNAMICS["lam"]) * syn,
                DYNAMICS["kappa"] * syn + drive[:, n] + spk @ weights["v_rec"],
            )
        surrogate = 1.0 / (1.0 + DYNAMICS["beta"] * (mem - 1.0).abs()) ** 2
        share = spikes.mean(dim=1)
        lower = (
            training["reg_lower_strength"]
            / (BATCH + N_HID)
            * 2
            * torch.clamp(share - training["reg_lower_threshold"], min=0)
            / N_STEPS
        )
        per_sample = spikes.sum(dim=(1, 2)) / N_HID
        upper = (
            training["reg_upper_strength"]
            / BATCH
            * 2
            * torch.clamp(per_sample - training["reg_upper_threshold"], min=0)
            / N_HID
        )
        assert (lower > 0).any() and (upper > 0).any(), "both penalties must act in this case"
        expected = (surrogate * (lower + upper[:, None])).pow(2).sum().sqrt()
    assert norms[-1] == pytest.approx(float(expected), rel=1e-12)
    assert norms[-1] > 0


def test_the_probe_leaves_the_weights_and_the_random_state_alone() -> None:
    weights, x, labels = _case()
    before = {k: v.detach().clone() for k, v in weights.items()}
    torch.manual_seed(123)
    drawn = torch.rand(3)
    torch.manual_seed(123)
    probe.membrane_gradient_norms(weights, x, labels, TRAINING, DYNAMICS)
    assert torch.equal(torch.rand(3), drawn)
    assert all(torch.equal(weights[k], before[k]) and weights[k].grad is None for k in weights)


def test_the_norms_are_repeatable_and_feed_the_indicator() -> None:
    from neurovisnn.modules.train.indicators import temporal_gradient_signature

    weights, x, labels = _case()
    first = probe.membrane_gradient_norms(weights, x, labels, TRAINING, DYNAMICS)
    second = probe.membrane_gradient_norms(weights, x, labels, TRAINING, DYNAMICS)
    assert np.array_equal(first, second) and (first >= 0).all()
    signature = temporal_gradient_signature(first)
    assert (signature.window_start, signature.window_end) == (N_STEPS // 2 + 1, N_STEPS)
    assert signature.regime in ("stable", "vanishing", "exploding")


def test_the_sparsity_trace_is_the_count_of_silent_units() -> None:
    from neurovisnn.modules.train.indicators import layer_sparsity

    weights, x, _ = _case()
    trace = probe.sparsity_trace(weights, x, DYNAMICS)
    with torch.no_grad():
        _, spikes = srnn.forward(weights, x, **DYNAMICS)
    expected = layer_sparsity(spikes.numpy()).mean(axis=0)
    assert trace.shape == (N_STEPS,)
    assert 0.0 < trace.min() < 1.0, "the case must have steps with some units active, not all"
    assert trace == pytest.approx(expected, abs=1e-15)
    # No unit can spike at the first step: every potential starts at zero.
    assert trace[0] == 1.0


def test_the_sparsity_trace_of_a_silent_network_is_one() -> None:
    weights, x, _ = _case(scale=0.0)
    assert np.array_equal(probe.sparsity_trace(weights, x, DYNAMICS), np.ones(N_STEPS))


def test_the_sparsity_trace_counts_a_spike_placed_by_hand() -> None:
    # One input channel, one recording, weights chosen so that exactly unit 0
    # spikes, once. With w = 100 from the input to unit 0, an input spike at
    # step 0 gives syn = 100 at step 1, mem = (1 - lam) * 100 = 10 at step 2:
    # unit 0 spikes at step 2. The reset then puts mem to (1 - lam) * syn again
    # at step 3, still above 1, so it spikes at every later step too.
    weights = {
        "w_in": torch.tensor([[100.0, 0.0]], requires_grad=True),
        "v_rec": torch.zeros((2, 2), requires_grad=True),
        "w_out": torch.zeros((2, N_OUT), requires_grad=True),
    }
    x = srnn.InputBatch(
        rows=torch.tensor([0]),
        steps=torch.tensor([0]),
        channels=torch.tensor([0]),
        n_recordings=1,
        n_steps=4,
        n_inputs=1,
    )
    trace = probe.sparsity_trace(weights, x, DYNAMICS)
    assert trace.tolist() == [1.0, 1.0, 0.5, 0.5]


def _decay_dynamics() -> dict:
    return dict(DYNAMICS)


def test_the_backward_decay_of_a_silent_network_without_recurrence_is_the_leak() -> None:
    weights, x, _ = _case()
    weights["w_in"] = torch.zeros_like(weights["w_in"])
    weights["v_rec"] = torch.zeros_like(weights["v_rec"])
    decay = probe.backward_decay(weights, x, _decay_dynamics(), step=N_STEPS - 1, max_lag=8)
    np.testing.assert_allclose(decay, DYNAMICS["lam"] ** np.arange(9), rtol=1e-12)
    assert probe.decay_slope(decay) == pytest.approx(np.log(DYNAMICS["lam"]), rel=1e-12)


def test_the_backward_decay_of_a_silent_recurrent_network_is_the_linear_recursion() -> None:
    # No input: every potential is 0, no unit fires, and the surrogate derivative
    # is the same constant everywhere. The network is then linear around 0 and a
    # perturbation of the potentials can be followed by hand, step by step.
    weights, x, _ = _case()
    weights["w_in"] = torch.zeros_like(weights["w_in"])
    lam, kappa, beta = DYNAMICS["lam"], DYNAMICS["kappa"], DYNAMICS["beta"]
    surrogate = 1.0 / (1.0 + beta * 1.0) ** 2
    v_rec = weights["v_rec"].detach().numpy()
    expected = [1.0]
    for lag in range(1, 9):
        mem, syn = np.eye(N_HID), np.zeros((N_HID, N_HID))  # one row per perturbed unit
        for _ in range(lag):
            mem, syn = lam * mem + (1.0 - lam) * syn, kappa * syn + surrogate * mem @ v_rec
        expected.append(float(np.sqrt((mem.sum(axis=1) ** 2).mean())))
    decay = probe.backward_decay(weights, x, _decay_dynamics(), step=N_STEPS - 2, max_lag=8)
    np.testing.assert_allclose(decay, expected, rtol=1e-12)
    assert not np.allclose(decay, lam ** np.arange(9), rtol=1e-6)  # the recurrence is seen


def test_the_backward_decay_is_cut_by_the_spikes_when_the_reset_is_detached() -> None:
    # Without recurrent weights the only way back is the membrane itself, and a
    # unit that fires at step n is reset: nothing of its potential reaches n + 1.
    weights, x, _ = _case()
    weights["v_rec"] = torch.zeros_like(weights["v_rec"])
    _, spikes = srnn.forward(weights, x, **DYNAMICS)
    spikes = spikes.detach().numpy()
    step = N_STEPS - 1
    assert 0 < spikes[:, :step].mean() < 1  # the case does fire
    expected = [1.0]
    for lag in range(1, 9):
        kept = np.prod(DYNAMICS["lam"] * (1.0 - spikes[:, step - lag : step]), axis=1)
        expected.append(float(np.sqrt((kept**2).mean())))
    decay = probe.backward_decay(weights, x, _decay_dynamics(), step=step, max_lag=8)
    np.testing.assert_allclose(decay, expected, rtol=1e-12, atol=1e-15)


def test_the_backward_decay_leaves_the_weights_alone_and_refuses_a_lag_before_the_start() -> None:
    weights, x, _ = _case()
    before = {name: w.detach().clone() for name, w in weights.items()}
    first = probe.backward_decay(weights, x, _decay_dynamics(), step=5, max_lag=5)
    second = probe.backward_decay(weights, x, _decay_dynamics(), step=5, max_lag=5)
    assert first.shape == (6,) and first[0] == 1.0
    np.testing.assert_array_equal(first, second)
    for name, w in weights.items():
        assert w.grad is None and torch.equal(w.detach(), before[name])
    with pytest.raises(ValueError, match="max_lag <= step"):
        probe.backward_decay(weights, x, _decay_dynamics(), step=3, max_lag=4)
    with pytest.raises(ValueError, match="max_lag <= step"):
        probe.backward_decay(weights, x, _decay_dynamics(), step=N_STEPS, max_lag=1)


def test_the_slope_refuses_a_cut_gradient() -> None:
    with pytest.raises(ValueError, match="cut"):
        probe.decay_slope(np.array([1.0, 0.5, 0.0, 0.0]))
    with pytest.raises(ValueError, match="at least 2 lags"):
        probe.decay_slope(np.array([1.0, 0.5]))


def test_the_membrane_path_is_the_backward_decay_of_a_network_without_recurrence() -> None:
    weights, x, _ = _case()
    weights["v_rec"] = torch.zeros_like(weights["v_rec"])
    step = N_STEPS - 1
    path = probe.membrane_path_decay(weights, x, _decay_dynamics(), step=step, max_lag=8)
    decay = probe.backward_decay(weights, x, _decay_dynamics(), step=step, max_lag=8)
    assert path.shape == (9,) and path[0] == 1.0
    np.testing.assert_allclose(path, decay, rtol=1e-12, atol=1e-15)


def test_the_membrane_path_ignores_the_recurrent_weights_and_stays_under_the_leak() -> None:
    # Spikes placed by hand: recording 0, unit 0 fires at step 9; nothing else fires.
    weights, x, _ = _case()
    weights["w_in"] = torch.zeros_like(weights["w_in"])  # silent network, recurrence kept
    lam = DYNAMICS["lam"]
    silent = probe.membrane_path_decay(weights, x, _decay_dynamics(), step=10, max_lag=6)
    np.testing.assert_allclose(silent, lam ** np.arange(7), rtol=1e-12)
    recurrent = probe.backward_decay(weights, x, _decay_dynamics(), step=10, max_lag=6)
    assert not np.allclose(recurrent, silent, rtol=1e-6)  # the recurrent path is left out

    weights, x, _ = _case()
    path = probe.membrane_path_decay(weights, x, _decay_dynamics(), step=N_STEPS - 1, max_lag=8)
    assert (path <= lam ** np.arange(9) + 1e-15).all()
    assert (path[1:] < lam ** np.arange(1, 9)).any()  # the case fires, so the path is cut


def test_the_membrane_path_refuses_a_reset_that_is_not_detached() -> None:
    weights, x, _ = _case()
    with pytest.raises(ValueError, match="detached reset"):
        probe.membrane_path_decay(
            weights, x, _decay_dynamics() | {"detach_reset": False}, step=5, max_lag=2
        )
    with pytest.raises(ValueError, match="max_lag <= step"):
        probe.membrane_path_decay(weights, x, _decay_dynamics(), step=3, max_lag=4)


def test_the_backward_decay_without_recurrent_gradient_is_the_membrane_path() -> None:
    # The recurrent weights are kept: the spikes are those of the full network.
    weights, x, _ = _case()
    step = N_STEPS - 1
    full = probe.backward_decay(weights, x, _decay_dynamics(), step=step, max_lag=8)
    ablated = probe.backward_decay(
        weights, x, _decay_dynamics(), step=step, max_lag=8, recurrent_gradient=False
    )
    path = probe.membrane_path_decay(weights, x, _decay_dynamics(), step=step, max_lag=8)
    np.testing.assert_allclose(ablated, path, rtol=1e-12, atol=1e-15)
    assert not np.allclose(full, ablated, rtol=1e-6)  # the recurrent path does carry gradient


def test_the_ablation_changes_the_gradient_and_not_the_forward_pass() -> None:
    weights, x, _ = _case()
    offsets = torch.zeros((BATCH, N_STEPS, N_HID), dtype=torch.float64)
    kept = probe._run(weights, x, offsets, **DYNAMICS)
    ablated = probe._run(weights, x, offsets, **DYNAMICS, recurrent_gradient=False)
    assert torch.equal(kept[0], ablated[0]) and torch.equal(kept[1], ablated[1])


def test_the_parts_of_the_gradient_add_up_and_the_cross_entropy_stops_at_the_last_maximum() -> None:
    weights, x, labels = _case()
    parts = probe.loss_gradient_parts(weights, x, labels, TRAINING, DYNAMICS)
    whole = probe.membrane_gradient_norms(weights, x, labels, TRAINING, DYNAMICS)
    np.testing.assert_allclose(parts["g"], whole, rtol=1e-10, atol=1e-18)
    readout, _ = srnn.forward(weights, x, **DYNAMICS)
    last = int(readout.detach().argmax(dim=1).max())
    assert parts["last_readout_max"] == last
    # A spike of step n reaches the readout at n + 2: nothing after last - 2 can matter.
    assert last >= 2 and (parts["cross_entropy"][last - 1 :] == 0).all()
    assert parts["cross_entropy"][: last - 1].max() > 0 and parts["penalty"].max() > 0
    for name, w in weights.items():
        assert w.grad is None, name


def test_the_probes_of_an_epoch_are_the_single_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    # The protocol of D036 is written for 2000 steps; the same code on 12 steps here.
    monkeypatch.setattr(probe, "DECAY_STEPS", (5, N_STEPS - 1))
    monkeypatch.setattr(probe, "DECAY_MAX_LAG", 4)
    weights, x, labels = _case()
    state = torch.random.get_rng_state()
    out = probe.epoch_probes(weights, x, labels, TRAINING, DYNAMICS)
    assert torch.equal(torch.random.get_rng_state(), state)
    parts = probe.loss_gradient_parts(weights, x, labels, TRAINING, DYNAMICS)
    assert out["g"].dtype == np.float32 and out["g"].shape == (N_STEPS,)
    np.testing.assert_array_equal(out["g"], parts["g"].astype(np.float32))
    np.testing.assert_array_equal(
        out["sparsity"], probe.sparsity_trace(weights, x, DYNAMICS).astype(np.float32)
    )
    assert out["decay"].shape == (2, 5)
    for row, step in zip(out["decay"], (5, N_STEPS - 1), strict=True):
        expected = probe.backward_decay(weights, x, _decay_dynamics(), step=step, max_lag=4)
        np.testing.assert_array_equal(row, expected.astype(np.float32))
    assert out["last_readout_max"] == parts["last_readout_max"]
    above = parts["penalty"] > parts["cross_entropy"]
    first = out["penalty_above_from"]
    assert above[first:].all() and (first == 0 or not above[first - 1])
    for name, w in weights.items():
        assert w.grad is None, name


def test_the_probes_of_an_epoch_refuse_a_trial_shorter_than_the_protocol() -> None:
    weights, x, labels = _case()
    with pytest.raises(ValueError, match="steps only"):
        probe.epoch_probes(weights, x, labels, TRAINING, DYNAMICS)
