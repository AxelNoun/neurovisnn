"""Render reference, perturbation and rescue of the trained network (narrative R3).

Consumes: ``references/shd/data/srnn_seed_<seed>.nir`` (``export_nir.py``),
``srnn_seed_<seed>_rescue.npz`` and
``references/shd/results/rescue_seed_<seed>.json`` (``perturb_srnn.py``, whose
docstring holds the protocol).
Produces, in ``references/shd/video/seed_<seed>_rescue/``: ``video.mp4``,
``still.png``, ``still.svg``, ``network.svg`` (not committed) and
``numbers.json`` (committed).
Working hypothesis: none is tested; the scene is an illustration. The three
conditions are computed on the same twenty recordings, so the interval of each
rate describes the spread between digits and says nothing about a difference
between two panels.

Not part of the installed package. Needs ``pip install -e ".[video,nir]"``. Run
from the root of the repository:

    python references/shd/make_rescue_video.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from neurovisnn.core.model import Design, Network, Recording
from neurovisnn.core.pipeline import render_all
from neurovisnn.core.scene import Scene
from neurovisnn.io import nir_adapter

HERE = Path(__file__).resolve().parent
BIN_MS = 10.0
SLOWDOWN = 10.0
FPS = 30
STILL_AT_MS = 300.0
# Node that marks where a NIR graph ends. It holds no cells: the readout units are
# drawn, it is not, which leaves room for the three panels.
NIR_END = "output"
DT_MS = 0.5  # simulation step of hparams.toml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-video", action="store_true", help="write the SVG and JSON only")
    args = parser.parse_args()
    out = args.output or HERE / "video" / f"seed_{args.seed}_rescue"

    needed = {
        args.data / f"srnn_seed_{args.seed}.nir": "export_nir.py",
        args.data / f"srnn_seed_{args.seed}_rescue.npz": "perturb_srnn.py",
        args.results / f"rescue_seed_{args.seed}.json": "perturb_srnn.py",
    }
    missing = [(path, script) for path, script in needed.items() if not path.is_file()]
    for path, script in missing:
        print(f"missing: {path}")
        print(f"  write it with: python references/shd/{script} --seed {args.seed}")
    if missing:
        return 1

    network = nir_adapter.load(args.data / f"srnn_seed_{args.seed}.nir")
    network = Network.build(
        [p for p in network.populations.values() if p.id != NIR_END],
        [p for p in network.projections if p.target != NIR_END],
        name=network.name,
    )
    found = json.loads((args.results / f"rescue_seed_{args.seed}.json").read_text(encoding="utf-8"))
    names = [condition["name"] for condition in found["conditions"]]
    with np.load(args.data / f"srnn_seed_{args.seed}_rescue.npz") as arrays:
        hidden = [arrays[f"hidden_{k}"] for k in range(len(names))]
        inputs = arrays["input"]
    recording = Recording(
        dt_ms=DT_MS,
        spikes={
            "input": np.concatenate([inputs] * len(names)).astype(np.uint8),
            "hidden": np.concatenate(hidden).astype(np.uint8),
        },
    )
    design = Design(
        conditions=[name for name in names for _ in range(len(inputs))],
        reference=names[0],
        weight_factors={
            condition["name"]: {
                key: factor
                for key, factor in (
                    (("hidden", "hidden"), condition["recurrent_weight_factor"]),
                    (("input", "hidden"), condition["input_weight_factor"]),
                )
                if factor != 1
            }
            for condition in found["conditions"]
        },
    )
    scene = Scene(
        title="Cutting the recurrence, then restoring the mean rate",
        status="illustration",
        narrative="R3",
        conditions=names,
        reference_condition=names[0],
        bin_ms=BIN_MS,
        slowdown=SLOWDOWN,
        fps=FPS,
    )
    result = render_all(
        network,
        recording,
        design,
        scene,
        out,
        # "Rescue" names the manipulation, not its success: the picture gives the accuracies.
        footer=f"Spiking Heidelberg Digits (Cramer et al. 2022), the same {len(inputs)} recordings "
        f"in each panel, seed {args.seed}. Accuracy on the whole test file: "
        + ", ".join(f"{100 * c['test_file']['accuracy']:.1f} %" for c in found["conditions"])
        + ".",
        video=not args.no_video,
        still_at_ms=STILL_AT_MS,
        extra_numbers={"rescue": found},
    )
    if result.audit_problems:
        print("AUDIT FAILED, nothing was rendered:")
        for problem in result.audit_problems:
            print(f"  - {problem}")
        return 1
    print("audit: rates recounted from spikes for each condition, pass")
    for name in result.files.values():
        print(f"wrote {out / name}")
    if result.frames_sha256:
        print(f"{result.n_frames} frames, sha256 of frames: {result.frames_sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
