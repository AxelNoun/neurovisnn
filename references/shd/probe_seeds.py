"""The probes of ``gradient_probe.py`` on the trained networks of the seeds.

Consumes: ``data/shd_train.h5``, ``data/srnn_seed_<n>.pt`` (kept weights) and
``hparams.toml``. The test file is never read. Produces, in ``results/``:

* ``--measure loss``: ``probes_loss_gradient.json``. For every seed and every
  full batch of its own validation recordings, in index order: where ``g(t)``
  peaks, the last step with a non-zero cross-entropy part, the first step from
  which the part of the penalties stays above it, the temporal gradient
  signature of the package, and the sparsity trace (minimum, its step, share
  of steps with a spike). The last, smaller batch is left out because ``g(t)``
  depends on the size of the batch.
* ``--measure decay``: ``backward_decay.json``. Protocol of D036
  (``docs/gouvernance/DECISIONS.md``), fixed before any value was read: the
  first batch of validation recordings of the seed; a gradient of one set at
  the steps of ``DECAY_STEPS``; lags 1 to ``DECAY_MAX_LAG``; the slope of the
  logarithm per step and its ratio to ``-dt / tau_mem``, the slope of the leak
  alone; no regime, no threshold. If the gradient is zero inside the window,
  the first lag where it is, and no slope. Then, per step, the mean of the
  ratio over the seeds with its 95 % Student interval. Added after the curves
  were seen, so exploratory (T028): next to each curve, what the membrane
  alone would carry with the same spikes (``membrane_path``).

Working hypothesis: exploratory for ``loss`` (the quantities were written down
on 10 December 2026 when only seed 0 had been looked at, T026); fixed in
advance for ``decay`` (D036, T024). The Student interval treats the seeds as
independent runs of one procedure; the batches of one seed are not
independent, so no interval is given over batches.

With ``--curves`` the full curves of ``--measure loss`` are also written to
``data/probes_loss_gradient_curves.json`` (not committed, a few megabytes).

Not part of the installed package. Run from the root of the repository:

    python references/shd/probe_seeds.py --measure loss
    python references/shd/probe_seeds.py --measure decay --device cpu

The numbers of T024 were computed on the processor and those of T026 on a
graphics card; another device can change the last digits.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gradient_probe as probe  # noqa: E402

from neurovisnn.core.stats import student_t_quantile  # noqa: E402
from neurovisnn.modules.train.indicators import temporal_gradient_signature  # noqa: E402

srnn = probe.srnn

EXPECTED_SEEDS = tuple(range(10))
BATCH_SIZE = 256  # the batch size of training: g(t) depends on it
DECAY_STEPS = (499, 999, 1499, 1999)  # 0-indexed: the steps 500, 1000, 1500 and 2000
DECAY_MAX_LAG = 200  # five membrane time constants at 0.5 ms per step
CONFIDENCE = 0.95
LATE_STEP = 1000  # "share of readout maxima before": the middle of the trial

DATA = HERE / "data"
RESULTS = HERE / "results"


def _load_setup(device: torch.device):
    hp = tomllib.loads((HERE / "hparams.toml").read_text(encoding="utf-8"))
    net, sim, extra = hp["network"], hp["simulation"], hp["not_in_the_article"]
    n_steps = round(sim["duration_ms"] / sim["dt_ms"])
    leak_slope = -sim["dt_ms"] / net["tau_mem_ms"]
    dynamics = {
        "kappa": math.exp(-sim["dt_ms"] / net["tau_syn_ms"]),
        "lam": math.exp(leak_slope),
        "beta": extra["surrogate_beta"],
        "detach_reset": extra["detach_reset"],
    }
    events = srnn.read_events(DATA / "shd_train.h5", sim["dt_ms"], sim["duration_ms"])
    return hp, n_steps, leak_slope, dynamics, events


def _load_seed(seed: int, hp: dict, events, device: torch.device):
    """Kept weights and validation indices of one seed; refuses an unexpected run."""
    path = DATA / f"srnn_seed_{seed}.pt"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: train the seed first (train_srnn.py --seed {seed})")
    state = torch.load(path, map_location=device, weights_only=False)
    n_epochs = hp["not_in_the_article"]["n_epochs"]
    if state["hparams"] != hp or state["seed"] != seed or len(state["log"]) != n_epochs:
        raise SystemExit(
            f"{path} does not come from a finished run of seed {seed} with the current hparams.toml"
        )
    fraction = hp["not_in_the_article"]["validation_fraction"]
    _, valid_idx = srnn.stratified_split(events.labels, fraction, np.random.default_rng(seed))
    weights = {k: v.clone().requires_grad_() for k, v in state["best"]["weights"].items()}
    return weights, valid_idx, state["best"]["epoch"]


def measure_loss(seeds, device: torch.device, with_curves: bool) -> tuple[dict, dict]:
    hp, n_steps, _, dynamics, events = _load_setup(device)
    net, training = hp["network"], hp["training"]
    rows, curves = [], []
    for seed in seeds:
        weights, valid_idx, kept_epoch = _load_seed(seed, hp, events, device)
        for batch in range(len(valid_idx) // BATCH_SIZE):
            chunk = valid_idx[batch * BATCH_SIZE : (batch + 1) * BATCH_SIZE]
            x, labels = srnn.make_batch(events, chunk, n_steps, net["n_inputs"], device)
            # The two parts of the loss, one backward pass each.
            parts = {}
            for name in ("cross_entropy", "penalty"):
                offsets = torch.zeros(
                    (BATCH_SIZE, n_steps, net["n_hidden"]), device=device, requires_grad=True
                )
                readout, spikes = probe.forward_with_offsets(weights, x, offsets, **dynamics)
                cross_entropy, penalty = srnn.loss_terms(readout, spikes, labels, training)
                loss = cross_entropy if name == "cross_entropy" else penalty
                (gradient,) = torch.autograd.grad(loss, offsets)
                parts[name] = (
                    gradient.pow(2).sum(dim=(0, 2)).sqrt().cpu().numpy().astype(np.float64)
                )
            g = probe.membrane_gradient_norms(weights, x, labels, training, dynamics)
            readout = readout.detach()
            step_of_max = readout.argmax(dim=1).cpu().numpy()  # (batch, classes)
            not_above = np.flatnonzero(parts["penalty"] <= parts["cross_entropy"])
            sparsity = probe.sparsity_trace(weights, x, dynamics)
            signature = temporal_gradient_signature(g)
            predicted = readout.max(dim=1).values.argmax(dim=1)
            rows.append(
                {
                    "seed": seed,
                    "kept_epoch": kept_epoch,
                    "batch": batch,
                    "g_argmax": int(g.argmax()),
                    "g_max": float(g.max()),
                    "g_last": float(g[-1]),
                    "slope": signature.slope,
                    "regime": signature.regime,
                    "num_floored": signature.num_floored,
                    "last_readout_max": int(step_of_max.max()),
                    "median_readout_max": float(np.median(step_of_max)),
                    "share_max_before_late_step": float((step_of_max < LATE_STEP).mean()),
                    "last_nonzero_cross_entropy": int(
                        np.flatnonzero(parts["cross_entropy"] > 0).max()
                    ),
                    "penalty_above_from": int(not_above.max()) + 1 if not_above.size else 0,
                    "sparsity_min": float(sparsity.min()),
                    "sparsity_argmin": int(sparsity.argmin()),
                    "spike_fraction": float(1 - sparsity.mean()),
                    "last_spike_step": int(np.flatnonzero(sparsity < 1).max()),
                    "accuracy": float((predicted == labels).float().mean()),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
            if with_curves:
                curves.append(
                    {
                        "seed": seed,
                        "batch": batch,
                        "g": g.tolist(),
                        "cross_entropy_part": parts["cross_entropy"].tolist(),
                        "penalty_part": parts["penalty"].tolist(),
                        "sparsity": sparsity.tolist(),
                    }
                )
    gaps = sorted({r["last_readout_max"] - r["last_nonzero_cross_entropy"] for r in rows})
    result = {
        "measure": "loss",
        "batch_size": BATCH_SIZE,
        "late_step": LATE_STEP,
        "last_readout_max_minus_last_nonzero_cross_entropy": gaps,
        "rows": rows,
    }
    return result, {"rows": curves}


def measure_decay(seeds, device: torch.device) -> dict:
    hp, n_steps, leak_slope, dynamics, events = _load_setup(device)
    rows = []
    for seed in seeds:
        weights, valid_idx, kept_epoch = _load_seed(seed, hp, events, device)
        x, _ = srnn.make_batch(
            events, valid_idx[:BATCH_SIZE], n_steps, hp["network"]["n_inputs"], device
        )
        for step in DECAY_STEPS:
            decay = probe.backward_decay(weights, x, dynamics, step=step, max_lag=DECAY_MAX_LAG)
            path = probe.membrane_path_decay(weights, x, dynamics, step=step, max_lag=DECAY_MAX_LAG)
            zero = np.flatnonzero(decay <= 0)
            slope = None if zero.size else probe.decay_slope(decay)
            rows.append(
                {
                    "seed": seed,
                    "kept_epoch": kept_epoch,
                    "step": step,
                    "first_zero_lag": int(zero[0]) if zero.size else None,
                    "slope": slope,
                    "ratio_to_leak": None if slope is None else slope / leak_slope,
                    "decay_at_max_lag": float(decay[-1]),
                    "decay": decay.tolist(),
                    # What the membrane alone would carry, spikes unchanged (T028).
                    "membrane_path": path.tolist(),
                }
            )
            shown = {k: v for k, v in rows[-1].items() if k not in ("decay", "membrane_path")}
            print(json.dumps(shown), flush=True)
    per_step = []
    for step in DECAY_STEPS:
        ratios = np.array(
            [r["ratio_to_leak"] for r in rows if r["step"] == step and r["slope"] is not None]
        )
        entry = {"step": step, "n_seeds_with_a_slope": int(ratios.size)}
        if ratios.size >= 2:
            half = (
                student_t_quantile((1 + CONFIDENCE) / 2, ratios.size - 1)
                * ratios.std(ddof=1)
                / math.sqrt(ratios.size)
            )
            entry |= {
                "ratio_mean": float(ratios.mean()),
                "ratio_sd": float(ratios.std(ddof=1)),
                "ratio_interval": [float(ratios.mean() - half), float(ratios.mean() + half)],
                "ratio_min": float(ratios.min()),
                "ratio_max": float(ratios.max()),
            }
        per_step.append(entry)
        print(json.dumps(entry), flush=True)
    return {
        "measure": "decay",
        "batch_size": BATCH_SIZE,
        "max_lag": DECAY_MAX_LAG,
        "leak_slope": leak_slope,
        "leak_at_max_lag": math.exp(leak_slope * DECAY_MAX_LAG),
        "confidence": CONFIDENCE,
        "per_step": per_step,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--measure", choices=("loss", "decay"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(EXPECTED_SEEDS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--curves", action="store_true", help="loss only: also write the curves")
    parser.add_argument("--output", type=Path, help="default: a file of results/ named after it")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    header = {"device": str(device), "torch": torch.__version__, "seeds": args.seeds}
    if args.measure == "loss":
        result, curves = measure_loss(args.seeds, device, args.curves)
        output = args.output or RESULTS / "probes_loss_gradient.json"
        if args.curves:
            curves_path = DATA / "probes_loss_gradient_curves.json"
            curves_path.write_text(json.dumps(header | curves), encoding="utf-8")
            print(f"wrote {curves_path}")
    else:
        result = measure_decay(args.seeds, device)
        output = args.output or RESULTS / "backward_decay.json"
    output.write_text(json.dumps(header | result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {output}: {len(result['rows'])} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
