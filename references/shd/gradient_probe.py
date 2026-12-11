"""Gradient of the loss with respect to the hidden membrane potentials, step by step.

Consumes: the weights of the network of ``train_srnn.py`` and one batch of
recordings. Produces: ``g(t)``, the L2 norm of the gradient of the training
loss with respect to the membrane potentials of the hidden layer at each time
step, which is the input of
``neurovisnn.modules.train.indicators.temporal_gradient_signature``.
Working hypothesis: the gradient is the one training uses, surrogate
derivative included; it is the quantity whose growth or decay along time the
indicator describes, not a derivative of the true, discontinuous network.

``train_srnn.forward`` does not keep its membrane potentials, so the same
equations are run here once more with a zero added to the membrane potential
of every step; the gradient with respect to that zero is the gradient with
respect to the potential. ``tests/test_shd_gradient_probe.py`` checks that
this second loop gives the readout and the spikes of ``train_srnn.forward``,
bit for bit.

The probe changes nothing: it draws no random number, and it leaves the
weights and their ``.grad`` as it found them.

The file also holds :func:`sparsity_trace`, the share of silent hidden units
at each time step for one batch, the input of the two sparsity indicators.

:func:`backward_decay` is a second reading of the backward pass, which does
not go through the training loss: a gradient set at one step, followed back
in time.

Not part of the installed package, and not called by ``train_srnn.py`` yet.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

# Protocol of the backward decay, fixed before any value was read (D036 in
# docs/gouvernance/DECISIONS.md). The steps are 0-indexed: 500, 1000, 1500, 2000.
DECAY_STEPS = (499, 999, 1499, 1999)
DECAY_MAX_LAG = 200  # five membrane time constants at 0.5 ms per step


def _load_train_srnn():
    """``train_srnn.py`` as a module, whether or not ``references/shd`` is on the path."""
    if "train_srnn" in sys.modules:
        return sys.modules["train_srnn"]
    spec = importlib.util.spec_from_file_location("train_srnn", HERE / "train_srnn.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_srnn"] = module
    spec.loader.exec_module(module)
    return module


srnn = _load_train_srnn()


def _run(
    weights: dict,
    x,
    offsets: torch.Tensor,
    *,
    kappa: float,
    lam: float,
    beta: float,
    detach_reset: bool,
    membrane_step: int | None = None,
    recurrent_gradient: bool = True,
):
    """The loop of ``train_srnn.forward`` with ``offsets[:, n]`` added to the potential of step n.

    With ``membrane_step`` the loop stops at that step and returns its hidden
    membrane potentials, shape (batch, hidden); otherwise it returns the
    readout and the spikes of the whole trial. Without ``recurrent_gradient``
    the forward pass is the same but no gradient goes through the recurrent
    weights.
    """
    batch = x.n_recordings
    n_hidden, n_out = weights["w_out"].shape
    drive = srnn.InputDrive.apply(weights["w_in"], x).unbind(dim=1)
    shift = offsets.unbind(dim=1)
    syn = drive[0].new_zeros((batch, n_hidden))
    mem = drive[0].new_zeros((batch, n_hidden))
    syn_out = drive[0].new_zeros((batch, n_out))
    mem_out = drive[0].new_zeros((batch, n_out))
    spikes, readout = [], []
    for n in range(len(drive)):
        mem = mem + shift[n]
        if n == membrane_step:
            return mem
        spk = srnn.FastSigmoidSpike.apply(mem - 1.0, beta)
        reset = spk.detach() if detach_reset else spk
        spikes.append(spk)
        readout.append(mem_out)
        recurrent_spk = spk if recurrent_gradient else spk.detach()
        mem, syn = (
            lam * mem * (1.0 - reset) + (1.0 - lam) * syn,
            kappa * syn + drive[n] + recurrent_spk @ weights["v_rec"],
        )
        mem_out, syn_out = (
            lam * mem_out + (1.0 - lam) * syn_out,
            kappa * syn_out + spk @ weights["w_out"],
        )
    return torch.stack(readout, dim=1), torch.stack(spikes, dim=1)


def forward_with_offsets(
    weights: dict,
    x,
    offsets: torch.Tensor,
    *,
    kappa: float,
    lam: float,
    beta: float,
    detach_reset: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``train_srnn.forward`` with ``offsets[:, n]`` added to the membrane potential of step n.

    ``offsets`` has shape (batch, steps, hidden). With zeros it gives exactly
    the readout and the spikes of ``train_srnn.forward``.
    """
    return _run(weights, x, offsets, kappa=kappa, lam=lam, beta=beta, detach_reset=detach_reset)


def membrane_gradient_norms(
    weights: dict, x, labels: torch.Tensor, training: dict, dynamics: dict
) -> np.ndarray:
    """``g(t)`` for one batch: shape (steps,), in forward order.

    The loss is the one of training, cross entropy plus the two penalties,
    with its mean over the batch: ``g`` therefore depends on the size of the
    batch, which must be kept the same from one epoch to the next.
    """
    n_hidden = weights["w_out"].shape[0]
    offsets = torch.zeros(
        (x.n_recordings, x.n_steps, n_hidden),
        device=weights["w_out"].device,
        dtype=weights["w_out"].dtype,
        requires_grad=True,
    )
    readout, spikes = forward_with_offsets(weights, x, offsets, **dynamics)
    cross_entropy, penalty = srnn.loss_terms(readout, spikes, labels, training)
    # autograd.grad, not backward: the .grad of the weights must stay untouched.
    (gradient,) = torch.autograd.grad(cross_entropy + penalty, offsets)
    return gradient.pow(2).sum(dim=(0, 2)).sqrt().cpu().numpy().astype(np.float64)


def loss_gradient_parts(
    weights: dict, x, labels: torch.Tensor, training: dict, dynamics: dict
) -> dict:
    """``g(t)`` with its cross-entropy part and its penalty part, and where the loss stops acting.

    Returns ``g``, ``cross_entropy`` and ``penalty``, each of shape (steps,),
    and ``last_readout_max``, the last step at which a readout unit of the
    batch reaches its maximum over time. The loss reads that maximum, so the
    cross-entropy part is exactly zero from ``last_readout_max - 1`` on: a
    spike of step n reaches the readout potential at step n + 2. ``g`` is the
    norm of the sum of the two gradients; it is ``membrane_gradient_norms`` up
    to rounding.
    """
    n_hidden = weights["w_out"].shape[0]
    offsets = torch.zeros(
        (x.n_recordings, x.n_steps, n_hidden),
        device=weights["w_out"].device,
        dtype=weights["w_out"].dtype,
        requires_grad=True,
    )
    readout, spikes = forward_with_offsets(weights, x, offsets, **dynamics)
    cross_entropy, penalty = srnn.loss_terms(readout, spikes, labels, training)
    (from_cross_entropy,) = torch.autograd.grad(cross_entropy, offsets, retain_graph=True)
    (from_penalty,) = torch.autograd.grad(penalty, offsets)

    def norm(gradient: torch.Tensor) -> np.ndarray:
        return gradient.pow(2).sum(dim=(0, 2)).sqrt().cpu().numpy().astype(np.float64)

    return {
        "g": norm(from_cross_entropy + from_penalty),
        "cross_entropy": norm(from_cross_entropy),
        "penalty": norm(from_penalty),
        "last_readout_max": int(readout.detach().argmax(dim=1).max()),
    }


def epoch_probes(weights: dict, x, labels: torch.Tensor, training: dict, dynamics: dict) -> dict:
    """What ``train_srnn.py --probes`` records after each epoch, on one fixed batch.

    ``g`` and ``sparsity``: shape (steps,). ``decay``: shape (len(DECAY_STEPS),
    DECAY_MAX_LAG + 1), the backward decay at the steps of D036.
    ``last_readout_max`` and ``penalty_above_from``, the first step from which
    the penalty part of ``g`` stays above its cross-entropy part: the two marks
    drawn on the curve of ``g``. Arrays in single precision, to keep the files small.
    """
    if x.n_steps <= max(DECAY_STEPS):
        raise ValueError(
            f"the backward decay is defined at the steps {DECAY_STEPS}; "
            f"the batch has {x.n_steps} steps only"
        )
    parts = loss_gradient_parts(weights, x, labels, training, dynamics)
    not_above = np.flatnonzero(parts["penalty"] <= parts["cross_entropy"])
    decay = [
        backward_decay(weights, x, dynamics, step=step, max_lag=DECAY_MAX_LAG)
        for step in DECAY_STEPS
    ]
    return {
        "g": parts["g"].astype(np.float32),
        "sparsity": sparsity_trace(weights, x, dynamics).astype(np.float32),
        "decay": np.stack(decay).astype(np.float32),
        "last_readout_max": parts["last_readout_max"],
        "penalty_above_from": int(not_above.max()) + 1 if not_above.size else 0,
    }


def backward_decay(
    weights: dict,
    x,
    dynamics: dict,
    *,
    step: int,
    max_lag: int,
    recurrent_gradient: bool = True,
) -> np.ndarray:
    """How a gradient set at one time step fades on its way back in time: shape (max_lag + 1,).

    A gradient of one is set on every hidden membrane potential of ``step``
    (0-indexed), for every recording of the batch; entry ``d`` is the root mean
    square, over recordings and units, of the gradient that reaches the
    potentials of ``step - d``. Entry 0 is therefore 1, whatever the batch.

    Unlike ``g(t)``, this does not depend on where the training loss acts: it
    reads the backward pass alone, surrogate derivative and detached reset
    included. Without recurrent weights and without spikes it is ``lam ** d``,
    the leak of the membrane. The vector of ones is a convention: another
    direction of the injected gradient gives other numbers.

    With ``recurrent_gradient=False`` the recurrent weights carry no gradient
    (the forward pass is unchanged): this ablation of the backward pass leaves
    the membrane as the only way back and, with a detached reset, gives
    :func:`membrane_path_decay`.
    """
    if not 0 <= max_lag <= step < x.n_steps:
        raise ValueError(
            f"need 0 <= max_lag <= step < {x.n_steps} steps, got step={step}, max_lag={max_lag}"
        )
    n_hidden = weights["w_out"].shape[0]
    offsets = torch.zeros(
        (x.n_recordings, x.n_steps, n_hidden),
        device=weights["w_out"].device,
        dtype=weights["w_out"].dtype,
        requires_grad=True,
    )
    membrane = _run(
        weights,
        x,
        offsets,
        **dynamics,
        membrane_step=step,
        recurrent_gradient=recurrent_gradient,
    )
    (gradient,) = torch.autograd.grad(membrane.sum(), offsets)
    mean_square = gradient[:, step - max_lag : step + 1].pow(2).mean(dim=(0, 2))
    return mean_square.sqrt().flip(0).cpu().numpy().astype(np.float64)


@torch.no_grad()
def membrane_path_decay(weights: dict, x, dynamics: dict, *, step: int, max_lag: int) -> np.ndarray:
    """:func:`backward_decay` along the membrane alone, no recurrent path: shape (max_lag + 1,).

    With a detached reset, the potential of a unit at step n reaches step
    n + 1 multiplied by ``lam`` if the unit was silent at n, and by 0 if it
    fired. Entry ``d`` is the root mean square, over recordings and units, of
    the product of these factors over the ``d`` steps before ``step``. It is
    what :func:`backward_decay` would give if the spikes of the network stayed
    the same and the recurrent weights carried no gradient; the difference
    between the two is what the recurrent path carries. It is at most
    ``lam ** d``.
    """
    if not dynamics["detach_reset"]:
        raise ValueError(
            "the membrane path is defined here for a detached reset only; "
            "without it the reset is one more way back for the gradient"
        )
    if not 0 <= max_lag <= step < x.n_steps:
        raise ValueError(
            f"need 0 <= max_lag <= step < {x.n_steps} steps, got step={step}, max_lag={max_lag}"
        )
    _, spikes = srnn.forward(weights, x, **dynamics)
    kept = dynamics["lam"] * (1.0 - spikes[:, step - max_lag : step])  # (batch, max_lag, hidden)
    # After the flip, index d - 1 holds the product over the steps step - d .. step - 1.
    products = kept.flip(1).cumprod(dim=1)
    rms = products.pow(2).mean(dim=(0, 2)).sqrt().cpu().numpy().astype(np.float64)
    return np.concatenate([[1.0], rms])


def decay_slope(decay: np.ndarray) -> float:
    """Least-squares slope of ``log decay[d]`` on the lag ``d``, lag 0 left out, per step.

    To be read against ``log(lam) = -dt / tau_mem``, the slope of the leak alone.
    """
    values = np.asarray(decay, dtype=np.float64)[1:]
    if values.size < 2:
        raise ValueError(f"a slope needs at least 2 lags after lag 0, got {values.size}")
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError(
            "the decay must be finite and positive at every lag; "
            "a zero means the gradient is cut, report the lag where it happens instead of a slope"
        )
    lags = np.arange(1, values.size + 1, dtype=np.float64)
    centred = lags - lags.mean()
    logs = np.log(values)
    return float((centred * (logs - logs.mean())).sum() / (centred * centred).sum())


@torch.no_grad()
def sparsity_trace(weights: dict, x, dynamics: dict) -> np.ndarray:
    """Share of silent hidden units at each time step, mean over the batch: shape (steps,).

    At one step and for one recording the sparsity is ``1 - n_active / n_units``
    (``neurovisnn.modules.train.indicators.layer_sparsity``). The mean over the
    recordings of a batch is taken here, because the indicators that follow
    (rolling mean, saturation alert) read one trace: they then describe the
    batch, not one recording.
    """
    _, spikes = srnn.forward(weights, x, **dynamics)
    n_hidden = spikes.shape[2]
    active = spikes.sum(dim=2) / n_hidden  # (batch, steps)
    return (1.0 - active.mean(dim=0)).cpu().numpy().astype(np.float64)
