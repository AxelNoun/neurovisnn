"""Render the first video on real data: the trained network on test recordings.

Consumes: ``references/shd/data/srnn_seed_<seed>.nir`` and
``srnn_seed_<seed>_test.nir`` (written by ``export_nir.py``) and the two result
files of the same seed in ``references/shd/results/``.
Produces, in ``references/shd/video/seed_<seed>/``: ``video.mp4``,
``still.png``, ``still.svg``, ``network.svg`` (not committed) and
``numbers.json`` (committed): the firing rates the video shows, the audit, and
the indicators of the ``train`` module on the same spikes.
Working hypothesis: the video shows the mean over the exported recordings, one
per class, so it describes the average response to a spoken digit and not the
response to one digit.

The scene is an illustration: nothing in it is a test of a hypothesis.

Not part of the installed package. Needs ``pip install -e ".[video,nir]"``. Run
from the root of the repository:

    python references/shd/make_video.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nir
import numpy as np

from neurovisnn.core.model import Design
from neurovisnn.core.pipeline import render_all
from neurovisnn.core.scene import Scene
from neurovisnn.io import nir_adapter
from neurovisnn.modules.train import (
    dead_neuron_ratio,
    layer_sparsity,
    spike_fraction,
)
from neurovisnn.modules.train.indicators import DEFAULT_TAU_DEAD

HERE = Path(__file__).resolve().parent
BIN_MS = 10.0
SLOWDOWN = 10.0
FPS = 30
STILL_AT_MS = 300.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, help="default: references/shd/video/seed_<seed>")
    parser.add_argument("--no-video", action="store_true", help="write the SVG and JSON only")
    args = parser.parse_args()
    out = args.output or HERE / "video" / f"seed_{args.seed}"

    training = json.loads((args.results / f"seed_{args.seed}.json").read_text(encoding="utf-8"))
    export = json.loads(
        (args.results / f"export_seed_{args.seed}.json").read_text(encoding="utf-8")
    )
    dt_ms = training["hparams"]["simulation"]["dt_ms"]

    network = nir_adapter.load(args.data / f"srnn_seed_{args.seed}.nir")
    data = nir.read_data(str(args.data / f"srnn_seed_{args.seed}_test.nir"))
    recording = nir_adapter.recording_from_nir_data(data, network, dt_ms=dt_ms)

    hidden = recording.spikes["hidden"]
    fraction = spike_fraction(hidden)
    sparsity = layer_sparsity(hidden)
    hz_per_fraction = 1000.0 / dt_ms
    extra = {
        "train": {
            "computed_on": (
                f"hidden spikes of the {recording.n_trials} recordings of the video, "
                "after training; not a trace over the epochs"
            ),
            "dead_neuron_ratio": dead_neuron_ratio(hidden),
            "tau_dead": DEFAULT_TAU_DEAD,
            # The threshold is a share of time steps, so its meaning in Hz follows dt.
            "tau_dead_in_hz_at_this_dt": DEFAULT_TAU_DEAD * hz_per_fraction,
            "silent_unit_ratio": float((fraction == 0).mean()),
            "unit_rate_hz": {
                "min": float(fraction.min() * hz_per_fraction),
                "median": float(np.median(fraction) * hz_per_fraction),
                "max": float(fraction.max() * hz_per_fraction),
            },
            "layer_sparsity_mean": float(sparsity.mean()),
            "layer_sparsity_min": float(sparsity.min()),
        },
        "training": {
            "result_file": f"references/shd/results/seed_{args.seed}.json",
            "seed": training["seed"],
            "test_accuracy": training["test"]["accuracy"],
            "test_accuracy_wilson_95": training["test"]["wilson_95"],
            "kept_epoch": training["kept_epoch"],
        },
        "recordings": export["recordings"],
    }

    scene = Scene(
        title="Recurrent spiking network on Spiking Heidelberg Digits",
        status="illustration",
        bin_ms=BIN_MS,
        slowdown=SLOWDOWN,
        fps=FPS,
    )
    footer = (
        f"Spiking Heidelberg Digits (Cramer et al. 2022), {recording.n_trials} test recordings, "
        f"one per class. Network of references/shd/train_srnn.py, seed {args.seed}, "
        f"test accuracy {100 * training['test']['accuracy']:.1f} %."
    )
    result = render_all(
        network,
        recording,
        Design(),
        scene,
        out,
        footer=footer,
        video=not args.no_video,
        still_at_ms=STILL_AT_MS,
        extra_numbers=extra,
    )
    if result.audit_problems:
        print("AUDIT FAILED, nothing was rendered:")
        for problem in result.audit_problems:
            print(f"  - {problem}")
        return 1
    print("audit: rates recounted from spikes, pass")
    for name in result.files.values():
        print(f"wrote {out / name}")
    if result.frames_sha256:
        print(f"{result.n_frames} frames, sha256 of frames: {result.frames_sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
