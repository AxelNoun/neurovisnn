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

Not part of the installed package, and not called by ``train_srnn.py`` yet.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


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
        spk = srnn.FastSigmoidSpike.apply(mem - 1.0, beta)
        reset = spk.detach() if detach_reset else spk
        spikes.append(spk)
        readout.append(mem_out)
        mem, syn = (
            lam * mem * (1.0 - reset) + (1.0 - lam) * syn,
            kappa * syn + drive[n] + spk @ weights["v_rec"],
        )
        mem_out, syn_out = (
            lam * mem_out + (1.0 - lam) * syn_out,
            kappa * syn_out + spk @ weights["w_out"],
        )
    return torch.stack(readout, dim=1), torch.stack(spikes, dim=1)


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
