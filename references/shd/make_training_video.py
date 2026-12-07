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
from neurovisnn.modules.train.narrative import render_training

HERE = Path(__file__).resolve().parent
FPS = 30
FRAMES_PER_EPOCH = 3
POPULATION = "hidden"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument(
        "--output", type=Path, help="default: references/shd/video/seed_<seed>_training"
    )
    parser.add_argument("--no-video", action="store_true", help="write the SVG and JSON only")
    args = parser.parse_args()
    out = args.output or HERE / "video" / f"seed_{args.seed}_training"

    training = json.loads((args.results / f"seed_{args.seed}.json").read_text(encoding="utf-8"))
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
    network = nir_adapter.load(args.data / f"srnn_seed_{args.seed}.nir")

    # A fraction rounded to six decimals can land on the threshold from below.
    on_threshold = int((fractions == DEFAULT_TAU_DEAD).sum())
    extra = {
        "training": {
            "result_file": f"references/shd/results/seed_{args.seed}.json",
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
        still_at_epoch=training["kept_epoch"],
        extra_numbers=extra,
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
