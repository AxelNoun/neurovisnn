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
