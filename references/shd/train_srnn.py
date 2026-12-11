"""Train the recurrent baseline of Cramer et al. (2022) on Spiking Heidelberg Digits.

Consumes: ``references/shd/data/shd_train.h5`` and ``shd_test.h5`` (written by
``fetch_shd.py``, never modified) and ``references/shd/hparams.toml``.
Produces: ``references/shd/results/seed_<seed>.json`` (accuracies, settings,
one line per epoch; committed) and ``references/shd/data/srnn_seed_<seed>.pt``
(weights of the kept epoch and state of the run; not committed).
Working hypothesis: the network, the loss and the optimiser are those of
sections 2.4 and 3.1 of the article (arXiv 1910.07407v3,
doi:10.1109/TNNLS.2020.3044364); what the article leaves open is listed under
``[not_in_the_article]`` in the hyperparameter file.

The model, in discrete time (equations 5 and 6 of the article)::

    S[n]   = 1 if u[n] > 1 else 0
    I[n+1] = kappa * I[n] + W S_in[n] + V S[n]
    u[n+1] = lambda * u[n] * (1 - S[n]) + (1 - lambda) * I[n]

with ``kappa = exp(-dt / tau_syn)`` and ``lambda = exp(-dt / tau_mem)``. The
readout units follow the same two equations without spikes nor reset, and the
class is the unit whose membrane potential reaches the highest value.

Not part of the installed package. Needs ``torch``, ``numpy`` and ``h5py``
(see ``requirements.txt``). Run from the root of the repository:

    python references/shd/train_srnn.py --seed 0

A run that was interrupted continues with the same command. The test file is
read once, after the last epoch.

With ``--probes`` the probes of ``gradient_probe.py`` are run after each epoch
on one fixed batch, the first validation recordings in index order, and
written to ``results/seed_<seed>_probes.npz``: the norm of the gradient of the
loss with respect to the hidden membrane potentials at each time step, the
sparsity of the hidden layer at each time step, and the backward decay of
D036 (``docs/gouvernance/DECISIONS.md``). They read the weights and change
nothing: the weights of a run with the probes are those of a run without.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

# cuBLAS needs this to give the same result twice; it must be set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_HPARAMS = HERE / "hparams.toml"
DATA_DIR = HERE / "data"
RESULTS_DIR = HERE / "results"
N_CHANNELS = 700  # input channels of the files
EVAL_BATCH_SIZE = 256  # memory only: the result does not depend on it
INPUT_CHUNK_STEPS = 250  # time steps of input made dense at once (0.18 GB for a batch of 256)
Z_95 = 1.959963984540054  # two-sided 95 % quantile of the standard normal


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class Events:
    """Spikes of a set of recordings, as (time step, channel) pairs.

    Small integer types: the training file holds tens of millions of spikes.
    """

    step: np.ndarray
    channel: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray  # events of recording i are offsets[i]:offsets[i + 1]
    n_dropped_spikes: int
    n_cut_recordings: int
    n_merged_spikes: int

    def __len__(self) -> int:
        return len(self.labels)


def read_events(path: Path, dt_ms: float, duration_ms: float) -> Events:
    """Read a file and put its spikes on the time grid.

    Spikes at or after ``duration_ms`` are dropped, as in the article, which
    simulates 1 s; the number of spikes and of recordings concerned is kept and
    written to the result file. Two spikes of one channel in the same time
    step are merged into one, and counted.
    """
    n_steps = round(duration_ms / dt_ms)
    steps, chans, offsets = [], [], [0]
    dropped = cut = merged = 0
    with h5py.File(path, "r") as handle:
        labels = np.asarray(handle["labels"], dtype=np.int64)
        times, units = handle["spikes/times"], handle["spikes/units"]
        for index in range(len(labels)):
            step = np.floor(np.asarray(times[index], dtype=np.float64) * 1000.0 / dt_ms)
            keep = step < n_steps
            dropped += int((~keep).sum())
            cut += int((~keep).any())
            channel = np.asarray(units[index], dtype=np.int64)[keep]
            cells = np.unique(step[keep].astype(np.int64) * N_CHANNELS + channel)
            merged += int(keep.sum()) - len(cells)
            steps.append((cells // N_CHANNELS).astype(np.int16))
            chans.append((cells % N_CHANNELS).astype(np.int16))
            offsets.append(offsets[-1] + len(cells))
    return Events(
        step=np.concatenate(steps),
        channel=np.concatenate(chans),
        labels=labels,
        offsets=np.asarray(offsets),
        n_dropped_spikes=dropped,
        n_cut_recordings=cut,
        n_merged_spikes=merged,
    )


@dataclass
class InputBatch:
    """Input spikes of a batch, as (recording, time step, channel) triples on the device.

    Kept as triples because the dense array of a batch of 256 (256 x 2000 x 700
    values) takes 1.4 GB; :meth:`dense` builds it for a stretch of time only.
    """

    rows: torch.Tensor
    steps: torch.Tensor
    channels: torch.Tensor
    n_recordings: int
    n_steps: int
    n_inputs: int

    def dense(self, start: int, stop: int) -> torch.Tensor:
        """Inputs of the time steps ``start`` to ``stop - 1``: (recordings, steps, channels)."""
        x = torch.zeros((self.n_recordings, stop - start, self.n_inputs), device=self.rows.device)
        inside = (self.steps >= start) & (self.steps < stop)
        x[self.rows[inside], self.steps[inside] - start, self.channels[inside]] = 1.0
        return x


def make_batch(
    events: Events, indices: np.ndarray, n_steps: int, n_inputs: int, device: torch.device
) -> tuple[InputBatch, torch.Tensor]:
    """Input spikes of the recordings ``indices``, and their labels."""
    rows, steps, chans = [], [], []
    for row, index in enumerate(indices):
        lo, hi = events.offsets[index], events.offsets[index + 1]
        rows.append(np.full(hi - lo, row, dtype=np.int64))
        steps.append(events.step[lo:hi].astype(np.int64))
        chans.append(events.channel[lo:hi].astype(np.int64))
    batch = InputBatch(
        rows=torch.from_numpy(np.concatenate(rows)).to(device),
        steps=torch.from_numpy(np.concatenate(steps)).to(device),
        channels=torch.from_numpy(np.concatenate(chans)).to(device),
        n_recordings=len(indices),
        n_steps=n_steps,
        n_inputs=n_inputs,
    )
    return batch, torch.from_numpy(events.labels[indices]).to(device)


def stratified_split(
    labels: np.ndarray, fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the training part and of the validation part, class by class."""
    train, valid = [], []
    for label in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == label))
        n_valid = round(fraction * len(members))
        valid.append(members[:n_valid])
        train.append(members[n_valid:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(valid))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class FastSigmoidSpike(torch.autograd.Function):
    """Step function forward; derivative of ``x / (1 + beta |x|)`` backward (equation 8)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, beta: float) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(x)
        ctx.beta = beta
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (x,) = ctx.saved_tensors
        return grad_output / (1.0 + ctx.beta * x.abs()) ** 2, None


class InputDrive(torch.autograd.Function):
    """``x @ w_in`` for the whole batch, computed by stretches of time.

    Same product as a dense ``x @ w_in`` and same gradient, without keeping
    the dense input in memory. Dense products on purpose: the sparse product of
    PyTorch on a graphics card gave different weights from one run to the next
    with the same seed (observed on 4 December 2026, torch 2.15.0).
    """

    @staticmethod
    def forward(ctx, w_in: torch.Tensor, x: InputBatch) -> torch.Tensor:  # type: ignore[override]
        ctx.x = x
        parts = [
            x.dense(start, min(start + INPUT_CHUNK_STEPS, x.n_steps)) @ w_in
            for start in range(0, x.n_steps, INPUT_CHUNK_STEPS)
        ]
        return torch.cat(parts, dim=1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        x = ctx.x
        grad = grad_output.new_zeros((x.n_inputs, grad_output.shape[2]))
        for start in range(0, x.n_steps, INPUT_CHUNK_STEPS):
            stop = min(start + INPUT_CHUNK_STEPS, x.n_steps)
            grad += x.dense(start, stop).flatten(0, 1).T @ grad_output[:, start:stop].flatten(0, 1)
        return grad, None


def init_weights(hp: dict, generator: torch.Generator, device: torch.device) -> dict:
    """Uniform on (-sqrt(k), sqrt(k)) with k = 1 / number of afferent connections.

    Section 2.4.3. The number of afferent connections is counted matrix by
    matrix (700 for the input weights, 128 for the recurrent and readout ones);
    the article does not say whether the two inputs of a hidden unit are pooled.
    """
    n_in, n_hid, n_out = hp["n_inputs"], hp["n_hidden"], hp["n_classes"]

    def uniform(fan_in: int, fan_out: int) -> torch.Tensor:
        bound = math.sqrt(1.0 / fan_in)
        w = (torch.rand((fan_in, fan_out), generator=generator) * 2.0 - 1.0) * bound
        return w.to(device).requires_grad_()

    return {
        "w_in": uniform(n_in, n_hid),
        "v_rec": uniform(n_hid, n_hid),
        "w_out": uniform(n_hid, n_out),
    }


def forward(
    weights: dict,
    x: InputBatch,
    *,
    kappa: float,
    lam: float,
    beta: float,
    detach_reset: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the network on a batch given by :func:`make_batch`.

    Returns the readout potentials, shape (batch, steps, classes), and the
    hidden spikes, shape (batch, steps, hidden).
    """
    batch = x.n_recordings
    n_hidden, n_out = weights["w_out"].shape
    # unbind, not drive[:, n] in the loop: the gradient of an indexing allocates
    # the whole (batch, steps, hidden) array again at every step.
    drive = InputDrive.apply(weights["w_in"], x).unbind(dim=1)
    syn = drive[0].new_zeros((batch, n_hidden))
    mem = drive[0].new_zeros((batch, n_hidden))
    syn_out = drive[0].new_zeros((batch, n_out))
    mem_out = drive[0].new_zeros((batch, n_out))
    spikes, readout = [], []
    for n in range(len(drive)):
        spk = FastSigmoidSpike.apply(mem - 1.0, beta)
        reset = spk.detach() if detach_reset else spk
        spikes.append(spk)
        readout.append(mem_out)
        # Every right-hand side uses the values of step n (equations 5 and 6).
        mem, syn = (
            lam * mem * (1.0 - reset) + (1.0 - lam) * syn,
            kappa * syn + drive[n] + spk @ weights["v_rec"],
        )
        mem_out, syn_out = (
            lam * mem_out + (1.0 - lam) * syn_out,
            kappa * syn_out + spk @ weights["w_out"],
        )
    return torch.stack(readout, dim=1), torch.stack(spikes, dim=1)


def loss_terms(
    readout: torch.Tensor, spikes: torch.Tensor, labels: torch.Tensor, tr: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross entropy on the maximum over time (equation 9) and the two penalties.

    Equations 10 and 11 are implemented as printed. As printed, equation 10
    penalises a unit whose share of time steps with a spike exceeds
    ``theta_l``, although the text calls it a lower threshold, and its
    denominator is ``N_batch + N``.
    """
    batch, _, n_hidden = spikes.shape
    cross_entropy = torch.nn.functional.cross_entropy(readout.max(dim=1).values, labels)
    per_unit = spikes.mean(dim=1)  # (batch, hidden): share of steps with a spike
    lower = (
        tr["reg_lower_strength"]
        / (batch + n_hidden)
        * torch.clamp(per_unit - tr["reg_lower_threshold"], min=0.0).pow(2).sum()
    )
    per_sample = spikes.sum(dim=(1, 2)) / n_hidden  # spikes per unit, in each sample
    upper = (
        tr["reg_upper_strength"]
        / batch
        * torch.clamp(per_sample - tr["reg_upper_threshold"], min=0.0).pow(2).sum()
    )
    return cross_entropy, lower + upper


@torch.no_grad()
def evaluate(weights: dict, events: Events, indices: np.ndarray, cfg: dict) -> dict:
    """Accuracy on ``indices``, and the share of time steps in which each hidden unit spikes."""
    correct = 0
    spike_steps = torch.zeros(cfg["network"]["n_hidden"], device=cfg["device"])
    predictions = []
    for start in range(0, len(indices), EVAL_BATCH_SIZE):
        chunk = indices[start : start + EVAL_BATCH_SIZE]
        x, y = make_batch(events, chunk, cfg["n_steps"], cfg["network"]["n_inputs"], cfg["device"])
        readout, spikes = forward(weights, x, **cfg["dynamics"])
        predicted = readout.max(dim=1).values.argmax(dim=1)
        correct += int((predicted == y).sum())
        spike_steps += spikes.sum(dim=(0, 1))
        predictions.append(predicted.cpu().numpy())
    fraction = (spike_steps / (len(indices) * cfg["n_steps"])).cpu().numpy()
    return {
        "accuracy": correct / len(indices),
        "n_correct": correct,
        "n": len(indices),
        "spike_fraction": fraction,
        "predictions": np.concatenate(predictions),
    }


def wilson_interval(n_correct: int, n: int) -> tuple[float, float]:
    """95 % Wilson interval of a proportion (recordings taken as independent draws)."""
    p = n_correct / n
    centre = (p + Z_95**2 / (2 * n)) / (1 + Z_95**2 / n)
    half = Z_95 * math.sqrt(p * (1 - p) / n + Z_95**2 / (4 * n**2)) / (1 + Z_95**2 / n)
    return centre - half, centre + half


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--hparams", type=Path, default=DEFAULT_HPARAMS)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--epochs", type=int, help="override n_epochs (for a trial run; written to the result)"
    )
    parser.add_argument("--tag", default="", help="suffix of the output files (for a trial run)")
    parser.add_argument(
        "--probes",
        action="store_true",
        help="record the gradient and sparsity probes after each epoch (changes no weight)",
    )
    args = parser.parse_args()

    with open(args.hparams, "rb") as handle:
        hp = tomllib.load(handle)
    net, sim, tr, extra = (
        hp["network"],
        hp["simulation"],
        hp["training"],
        hp["not_in_the_article"],
    )
    if tr["loss"] != "max_over_time":
        raise NotImplementedError("only the max-over-time loss is written")
    if not extra["binary_inputs"]:
        raise NotImplementedError("only binary inputs are written")
    if net["n_inputs"] != N_CHANNELS:
        raise ValueError(f"the files have {N_CHANNELS} channels, n_inputs is {net['n_inputs']}")
    n_epochs = extra["n_epochs"] if args.epochs is None else args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {
        "network": net,
        "device": device,
        "n_steps": round(sim["duration_ms"] / sim["dt_ms"]),
        "dynamics": {
            "kappa": math.exp(-sim["dt_ms"] / net["tau_syn_ms"]),
            "lam": math.exp(-sim["dt_ms"] / net["tau_mem_ms"]),
            "beta": extra["surrogate_beta"],
            "detach_reset": extra["detach_reset"],
        },
    }
    name = f"seed_{args.seed}{args.tag}"
    state_path = args.data / f"srnn_{name}.pt"
    result_path = args.results / f"{name}.json"
    probes_path = args.results / f"{name}_probes.npz"

    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rng = np.random.default_rng(args.seed)

    print(f"reading {args.data / 'shd_train.h5'}", flush=True)
    train_events = read_events(args.data / "shd_train.h5", sim["dt_ms"], sim["duration_ms"])
    # The split is drawn first, so that it depends on the seed only.
    train_idx, valid_idx = stratified_split(train_events.labels, extra["validation_fraction"], rng)

    generator = torch.Generator().manual_seed(args.seed)
    weights = init_weights(net, generator, device)
    optimiser = torch.optim.Adamax(
        list(weights.values()),
        lr=tr["learning_rate"],
        betas=(tr["adamax_beta1"], tr["adamax_beta2"]),
    )
    log: list[dict] = []
    best = {"epoch": 0, "valid_accuracy": -1.0, "weights": None}
    seconds = 0.0
    probes: list[dict] = []
    probe_seconds = 0.0
    if args.probes:
        # Imported here: a run without the probes must not depend on that file.
        import gradient_probe

        # One batch, the same at every epoch, because g(t) depends on the batch
        # size; validation recordings, never the test file.
        probe_idx = valid_idx[: tr["batch_size"]]
        probe_x, probe_y = make_batch(
            train_events, probe_idx, cfg["n_steps"], net["n_inputs"], device
        )

    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["hparams"] != hp or state["n_epochs"] != n_epochs:
            sys.exit(
                f"{state_path} was written with other settings; "
                "move it away or use --tag to start a separate run"
            )
        with torch.no_grad():
            for key, value in state["weights"].items():
                weights[key].copy_(value)
        optimiser.load_state_dict(state["optimiser"])
        rng.bit_generator.state = state["rng"]
        log, best, seconds = state["log"], state["best"], state["seconds"]
        if args.probes != ("probes" in state):
            sys.exit(
                f"{state_path} was written {'with' if 'probes' in state else 'without'} --probes; "
                "continue it the same way or use --tag to start a separate run"
            )
        if args.probes:
            probes, probe_seconds = state["probes"], state["probe_seconds"]
        print(f"continuing after epoch {len(log)}", flush=True)

    for epoch in range(len(log) + 1, n_epochs + 1):
        started = time.perf_counter()
        order = rng.permutation(train_idx)
        sums = {"cross_entropy": 0.0, "penalty": 0.0, "correct": 0}
        for start in range(0, len(order), tr["batch_size"]):
            chunk = order[start : start + tr["batch_size"]]
            x, y = make_batch(train_events, chunk, cfg["n_steps"], net["n_inputs"], device)
            readout, spikes = forward(weights, x, **cfg["dynamics"])
            cross_entropy, penalty = loss_terms(readout, spikes, y, tr)
            optimiser.zero_grad(set_to_none=True)
            (cross_entropy + penalty).backward()
            optimiser.step()
            sums["cross_entropy"] += float(cross_entropy.detach()) * len(chunk)
            sums["penalty"] += float(penalty.detach()) * len(chunk)
            sums["correct"] += int((readout.max(dim=1).values.argmax(dim=1) == y).sum())
        valid = evaluate(weights, train_events, valid_idx, cfg)
        seconds += time.perf_counter() - started
        entry = {
            "epoch": epoch,
            "train_cross_entropy": sums["cross_entropy"] / len(order),
            "train_penalty": sums["penalty"] / len(order),
            # Measured while the weights change, batch after batch.
            "train_accuracy_running": sums["correct"] / len(order),
            "valid_accuracy": valid["accuracy"],
            "valid_hidden_spike_fraction_mean": float(valid["spike_fraction"].mean()),
            "valid_hidden_spike_fraction": [round(float(v), 6) for v in valid["spike_fraction"]],
        }
        if not all(math.isfinite(entry[k]) for k in ("train_cross_entropy", "train_penalty")):
            sys.exit(f"epoch {epoch}: the loss is not finite; nothing more is written")
        log.append(entry)
        # Strictly better: at equal validation accuracy the earlier epoch is kept.
        if valid["accuracy"] > best["valid_accuracy"]:
            best = {
                "epoch": epoch,
                "valid_accuracy": valid["accuracy"],
                "weights": {k: v.detach().clone() for k, v in weights.items()},
            }
        saved = {
            "hparams": hp,
            "n_epochs": n_epochs,
            "seed": args.seed,
            "weights": {k: v.detach() for k, v in weights.items()},
            "optimiser": optimiser.state_dict(),
            "rng": rng.bit_generator.state,
            "log": log,
            "best": best,
            "seconds": seconds,
        }
        if args.probes:
            # After the timing of the epoch and outside it: weights of the end of the epoch.
            probe_started = time.perf_counter()
            probes.append(
                gradient_probe.epoch_probes(weights, probe_x, probe_y, tr, cfg["dynamics"])
            )
            probe_seconds += time.perf_counter() - probe_started
            saved["probes"], saved["probe_seconds"] = probes, probe_seconds
        args.data.mkdir(parents=True, exist_ok=True)
        torch.save(saved, state_path)
        print(
            f"epoch {epoch:3d}/{n_epochs}  loss {entry['train_cross_entropy']:.4f}  "
            f"train {entry['train_accuracy_running']:.4f}  valid {valid['accuracy']:.4f}  "
            f"best {best['valid_accuracy']:.4f} (epoch {best['epoch']})  "
            f"{time.perf_counter() - started:.0f} s",
            flush=True,
        )

    # The test file is opened here and nowhere else.
    test_events = read_events(args.data / "shd_test.h5", sim["dt_ms"], sim["duration_ms"])
    test_idx = np.arange(len(test_events))
    kept = evaluate(best["weights"], test_events, test_idx, cfg)
    last = evaluate(weights, test_events, test_idx, cfg)
    low, high = wilson_interval(kept["n_correct"], kept["n"])
    result = {
        "script": "references/shd/train_srnn.py",
        # Of the files as they were at the end of the run, to tell which version ran.
        "sha256": {
            "train_srnn.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "hparams": hashlib.sha256(args.hparams.read_bytes()).hexdigest(),
        },
        "reference": {
            "article": "Cramer et al. (2022), doi:10.1109/TNNLS.2020.3044364, Table 1",
            "test_accuracy_mean": 0.714,
            "test_accuracy_sd": 0.019,
            "n_experiments": 10,
        },
        "seed": args.seed,
        "hparams": hp,
        "n_epochs_run": n_epochs,
        "n_epochs_overridden": args.epochs is not None,
        "data": {
            "n_train": len(train_idx),
            "n_valid": len(valid_idx),
            "n_test": len(test_events),
            "spikes_dropped_after_duration": {
                "train_file": {
                    "spikes": train_events.n_dropped_spikes,
                    "recordings": train_events.n_cut_recordings,
                },
                "test_file": {
                    "spikes": test_events.n_dropped_spikes,
                    "recordings": test_events.n_cut_recordings,
                },
            },
            "spikes_merged_in_one_time_step": {
                "train_file": train_events.n_merged_spikes,
                "test_file": test_events.n_merged_spikes,
            },
        },
        "test": {
            "accuracy": kept["accuracy"],
            "n_correct": kept["n_correct"],
            "n": kept["n"],
            "wilson_95": [low, high],
            "weights": f"epoch {best['epoch']}, the best validation accuracy (first if tied)",
        },
        "valid_accuracy_of_kept_epoch": best["valid_accuracy"],
        "kept_epoch": best["epoch"],
        # Reported for information: not used to choose anything.
        "test_accuracy_last_epoch": last["accuracy"],
        "test_hidden_spike_fraction_mean": float(kept["spike_fraction"].mean()),
        "training_seconds": round(seconds, 1),
        "peak_gpu_memory_mb": (
            round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "h5py": h5py.__version__,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "platform": platform.system(),
        },
        "epochs": log,
    }
    args.results.mkdir(parents=True, exist_ok=True)
    if args.probes:
        np.savez_compressed(
            probes_path,
            g=np.stack([p["g"] for p in probes]),
            sparsity=np.stack([p["sparsity"] for p in probes]),
            decay=np.stack([p["decay"] for p in probes]),
            last_readout_max=np.array([p["last_readout_max"] for p in probes]),
            penalty_above_from=np.array([p["penalty_above_from"] for p in probes]),
            decay_steps=np.array(gradient_probe.DECAY_STEPS),
            recordings=probe_idx,
        )
        result["probes"] = {
            "file": probes_path.name,
            "recordings": "the first validation recordings in index order, one batch",
            "n_recordings": len(probe_idx),
            "arrays": "one row per epoch: g and sparsity (steps), decay (steps of D036, lags)",
            "decay_steps": list(gradient_probe.DECAY_STEPS),
            "decay_max_lag": gradient_probe.DECAY_MAX_LAG,
            "seconds": round(probe_seconds, 1),
        }
    # Bytes, not text: the file must end with LF on every system.
    result_path.write_bytes((json.dumps(result, indent=1) + "\n").encode("utf-8"))
    print(
        f"test accuracy {kept['accuracy']:.4f} ({kept['n_correct']}/{kept['n']}), "
        f"95 % interval [{low:.4f}, {high:.4f}], weights of epoch {best['epoch']}"
    )
    shown = result_path.relative_to(ROOT) if result_path.is_relative_to(ROOT) else result_path
    print(f"wrote {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
