"""Render the training run of one seed epoch by epoch (narrative R5).

Consumes: ``references/shd/results/seed_<seed>.json`` (written by
``train_srnn.py``; one entry per epoch) and
``references/shd/data/srnn_seed_<seed>.nir`` (written by ``export_nir.py``;
used for the diagram only).
Produces, in ``references/shd/video/seed_<seed>_training/``: ``video.mp4``,
``still.png``, ``still.svg``, ``network.svg`` (not committed) and
``numbers.json`` (committed).
Working hypothesis: the seed shown is fixed by the caller before the other
seeds are looked at; the still is taken at the epoch whose weights were kept,
which the training script chose on the validation recordings.

What is shown, once per epoch: the training and validation accuracies, the
share of hidden units under the threshold of the dead neuron ratio, the share
of hidden units without a spike, and the mean rate of the hidden layer. All of
them are measured on the validation recordings, except the training accuracy,
which is the running accuracy over the batches of the epoch. The spike
fractions of the result file are rounded to six decimals.

When the run was made with ``train_srnn.py --probes``, a second row of panels
shows what the probes measured at the current epoch on one batch of 256
validation recordings (``results/seed_<seed>_probes.npz``): the norm ``g(t)``
of the gradient of the loss with respect to the hidden membrane potentials,
as a share of its maximum over the run, with the two marks of D036; the share
of hidden units that spike at each time step; and what is left of a gradient
set at one step after ``d`` steps back, next to the leak of the membrane
alone. No regime is named and no threshold is drawn
(``docs/gouvernance/DECISIONS.md``, D036, T022, T027). The picture shows the
decay at one step only, ``DECAY_STEP_SHOWN``; the file of the probes holds the
four steps.

Not part of the installed package. Run from the root of the repository:

    python references/shd/make_training_video.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from neurovisnn.core.scene import Scene
from neurovisnn.io import nir_adapter
from neurovisnn.modules.train.indicators import DEFAULT_TAU_DEAD
from neurovisnn.modules.train.log import TrainingLog
from neurovisnn.modules.train.narrative import EpochTrace, render_training

HERE = Path(__file__).resolve().parent
FPS = 30
FRAMES_PER_EPOCH = 3
POPULATION = "hidden"
DECAY_STEP_SHOWN = 499  # 0-indexed, the step 500: where the network is most active
Y_MAX_CHOICES = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)  # top of the panel of active units


def probe_traces(probes, training: dict) -> tuple[list[EpochTrace], dict]:
    """The three panels of the probes, and what was done to the numbers to draw them."""
    g = np.asarray(probes["g"], dtype=float)
    active = 1.0 - np.asarray(probes["sparsity"], dtype=float)
    decay_steps = [int(v) for v in probes["decay_steps"]]
    decay = np.asarray(probes["decay"], dtype=float)[:, decay_steps.index(DECAY_STEP_SHOWN)]
    n_steps, n_lags = g.shape[1], decay.shape[1]
    hp = training["hparams"]
    leak = np.exp(-hp["simulation"]["dt_ms"] / hp["network"]["tau_mem_ms"] * np.arange(n_lags))
    g_top = float(g.max())
    active_top = next(y for y in Y_MAX_CHOICES if y >= float(active.max()))
    # The decay starts at 1 and the recurrent path can push it above the leak, never above 1
    # in the runs seen so far; a value above 1 is refused by the rendering, not clipped.
    steps = np.arange(1, n_steps + 1)
    traces = [
        EpochTrace(
            title="Gradient norm g(t)",
            x_values=steps,
            x_label="time step - this epoch",
            curves={"share of its maximum over the run": g / g_top},
            marks={
                "last maximum": np.asarray(probes["last_readout_max"]) + 1,
                "penalties above": np.asarray(probes["penalty_above_from"]) + 1,
            },
            note=(
                "L2 norm, over 256 validation recordings and the hidden units, of the gradient "
                "of the training loss with respect to the membrane potentials at each time "
                f"step, divided by its maximum over all epochs ({g_top:.6g}). 'last maximum': "
                "the last step at which a readout unit reaches its maximum. 'penalties above': "
                "the first step from which the part of the penalties stays above the "
                "cross-entropy part."
            ),
        ),
        EpochTrace(
            title="Hidden units that spike",
            x_values=steps,
            x_label="time step - 256 validation recordings",
            curves={"share of the layer": active},
            y_max=active_top,
            note="One minus the layer sparsity, mean over the same 256 recordings.",
        ),
        EpochTrace(
            title=f"Gradient left, set at step {DECAY_STEP_SHOWN + 1}",
            x_values=np.arange(n_lags),
            x_label="steps back - this epoch",
            curves={"network": decay, "leak alone": np.tile(leak, (len(decay), 1))},
            note=(
                "Root mean square, over recordings and units, of the gradient that reaches "
                f"step {DECAY_STEP_SHOWN + 1} - d when a gradient of one is set on every hidden "
                f"membrane potential of step {DECAY_STEP_SHOWN + 1} (D036). Leak alone: "
                "exp(-d * dt / tau_mem)."
            ),
        ),
    ]
    summary = {
        "file": training["probes"]["file"],
        "recordings": training["probes"]["recordings"],
        "g_maximum_over_the_run": g_top,
        "active_units_maximum_over_the_run": float(active.max()),
        "active_units_panel_top": active_top,
        "decay_step_shown": DECAY_STEP_SHOWN,
        "decay_steps_in_the_file": decay_steps,
    }
    return traces, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument(
        "--output", type=Path, help="default: references/shd/video/seed_<seed>_training"
    )
    parser.add_argument("--no-video", action="store_true", help="write the SVG and JSON only")
    parser.add_argument("--page", action="store_true", help="also write page.html")
    parser.add_argument("--tag", default="", help="suffix of the result file (see train_srnn.py)")
    args = parser.parse_args()
    name = f"seed_{args.seed}{args.tag}"
    out = args.output or HERE / "video" / f"{name}_training"

    result_file = args.results / f"{name}.json"
    network_file = args.data / f"srnn_seed_{args.seed}.nir"
    missing = False
    if not result_file.is_file():
        print(f"missing: {result_file}")
        print(f"  write it with: python references/shd/train_srnn.py --seed {args.seed}")
        missing = True
    if not network_file.is_file():
        # The diagram is read from the exported network, which needs the kept weights.
        print(f"missing: {network_file}")
        print(
            f"  write it with: python references/shd/export_nir.py --seed {args.seed} "
            f"(needs data/srnn_seed_{args.seed}.pt, written by train_srnn.py)"
        )
        missing = True
    if missing:
        return 1
    training = json.loads(result_file.read_text(encoding="utf-8"))
    entries = training["epochs"]
    fractions = np.asarray([e["valid_hidden_spike_fraction"] for e in entries], dtype=float)
    n_valid = training["data"]["n_valid"]
    log = TrainingLog(
        epochs=np.asarray([e["epoch"] for e in entries], dtype=int),
        dt_ms=training["hparams"]["simulation"]["dt_ms"],
        spike_fraction={POPULATION: fractions},
        scalars={
            "validation": np.asarray([e["valid_accuracy"] for e in entries], dtype=float),
            "training": np.asarray([e["train_accuracy_running"] for e in entries], dtype=float),
        },
        evaluated_on=f"{n_valid} validation recordings",
    )
    network = nir_adapter.load(network_file)

    # A fraction rounded to six decimals can land on the threshold from below.
    on_threshold = int((fractions == DEFAULT_TAU_DEAD).sum())
    extra = {
        "training": {
            "result_file": f"references/shd/results/{name}.json",
            "seed": training["seed"],
            "kept_epoch": training["kept_epoch"],
            "test_accuracy": training["test"]["accuracy"],
            "test_accuracy_wilson_95": training["test"]["wilson_95"],
        },
        "measured_on": {
            "validation": f"{n_valid} recordings set aside from the training file",
            "training": "running accuracy over the batches of the epoch, weights changing",
        },
        "spike_fractions_rounded_to": 1e-6,
        "spike_fractions_equal_to_tau_dead": on_threshold,
    }
    traces: list[EpochTrace] = []
    not_shown = [
        "layer sparsity (needs the spikes of every time step)",
        "temporal gradient signature (needs the gradient norms)",
    ]
    if "probes" in training:
        with np.load(args.results / training["probes"]["file"]) as probes:
            traces, extra["probes"] = probe_traces(probes, training)
        not_shown = [
            "a regime of the gradient (stable, vanishing): g(t) follows where the loss acts",
            "the backward decay at the other steps of D036: in the file of the probes",
        ]
    scene = Scene(
        title="Training on Spiking Heidelberg Digits",
        status="illustration",
        narrative="R5",
        fps=FPS,
    )
    footer = (
        f"Spiking Heidelberg Digits (Cramer et al. 2022). Network of references/shd/train_srnn.py, "
        f"seed {args.seed}. Test accuracy with the kept weights: "
        f"{100 * training['test']['accuracy']:.1f} %."
    )
    result = render_training(
        network,
        log,
        scene,
        out,
        population=POPULATION,
        accuracies=("validation", "training"),
        marks={"kept": training["kept_epoch"]},
        frames_per_epoch=FRAMES_PER_EPOCH,
        footer=footer,
        video=not args.no_video,
        page=args.page,
        still_at_epoch=training["kept_epoch"],
        extra_numbers=extra,
        traces=traces,
        not_shown=not_shown,
    )
    if result.audit_problems:
        print("AUDIT FAILED, nothing was rendered:")
        for problem in result.audit_problems:
            print(f"  - {problem}")
        return 1
    print("audit: series recounted from the spike fractions, pass")
    for name in result.files.values():
        print(f"wrote {out / name}")
    if result.frames_sha256:
        print(f"{result.n_frames} frames, sha256 of frames: {result.frames_sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
