"""Render two conditions side by side on real data: English and German digits (narrative R2).

Consumes: ``references/shd/data/srnn_seed_<seed>.nir`` and
``srnn_seed_<seed>_test.nir`` (written by ``export_nir.py``) and the two result
files of the same seed in ``references/shd/results/``.
Produces, in ``references/shd/video/seed_<seed>_languages/``: ``video.mp4``,
``still.png``, ``still.svg``, ``network.svg`` (not committed) and
``numbers.json`` (committed).
Working hypothesis: the two conditions are the two languages of the data set,
classes 0 to 9 (English) and 10 to 19 (German), a split fixed by the data set
and written here before any rendering was looked at. The exported recordings
are one per class, so each condition has ten trials and a trial is a digit.

What the picture can and cannot say. The interval drawn with each rate is the
95 % Student interval of the mean over the ten digits of a language: it
describes the spread between digits, not between speakers or repetitions. The
speakers are not balanced between the two languages, and nothing is tested:
the scene is an illustration, and no difference between the panels is claimed.

Not part of the installed package. Needs ``pip install -e ".[video,nir]"``. Run
from the root of the repository:

    python references/shd/make_conditions_video.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nir

from neurovisnn.core.model import Design
from neurovisnn.core.pipeline import render_all
from neurovisnn.core.scene import Scene
from neurovisnn.io import nir_adapter

HERE = Path(__file__).resolve().parent
BIN_MS = 10.0
SLOWDOWN = 10.0
FPS = 30
STILL_AT_MS = 300.0
# Classes of Spiking Heidelberg Digits: 0 to 9 are English digits, 10 to 19 German ones
# (``extra/keys`` of the data files). English comes first because it is class 0, not
# because it is a baseline.
FIRST_GERMAN_CLASS = 10
CONDITIONS = ("English", "German")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument(
        "--output", type=Path, help="default: references/shd/video/seed_<seed>_languages"
    )
    parser.add_argument("--no-video", action="store_true", help="write the SVG and JSON only")
    args = parser.parse_args()
    out = args.output or HERE / "video" / f"seed_{args.seed}_languages"

    needed = {
        args.results / f"seed_{args.seed}.json": f"train_srnn.py --seed {args.seed}",
        args.results / f"export_seed_{args.seed}.json": f"export_nir.py --seed {args.seed}",
        args.data / f"srnn_seed_{args.seed}.nir": f"export_nir.py --seed {args.seed}",
        args.data / f"srnn_seed_{args.seed}_test.nir": f"export_nir.py --seed {args.seed}",
    }
    missing = [(path, command) for path, command in needed.items() if not path.is_file()]
    for path, command in missing:
        print(f"missing: {path}")
        print(f"  write it with: python references/shd/{command}")
    if missing:
        return 1

    training = json.loads((args.results / f"seed_{args.seed}.json").read_text(encoding="utf-8"))
    export = json.loads(
        (args.results / f"export_seed_{args.seed}.json").read_text(encoding="utf-8")
    )
    dt_ms = training["hparams"]["simulation"]["dt_ms"]
    network = nir_adapter.load(args.data / f"srnn_seed_{args.seed}.nir")
    data = nir.read_data(str(args.data / f"srnn_seed_{args.seed}_test.nir"))
    recording = nir_adapter.recording_from_nir_data(data, network, dt_ms=dt_ms)

    labels = export["recordings"]["labels"]
    if len(labels) != recording.n_trials:
        print(f"{len(labels)} labels in the export file for {recording.n_trials} recordings")
        return 1
    conditions = [CONDITIONS[int(label >= FIRST_GERMAN_CLASS)] for label in labels]
    counts = {name: conditions.count(name) for name in CONDITIONS}
    if min(counts.values()) < 2:
        print(f"a condition has fewer than two recordings: {counts}")
        return 1
    predicted = export["recordings"]["predicted"]
    extra = {
        "conditions": {
            "rule": (
                f"classes 0 to {FIRST_GERMAN_CLASS - 1} are English digits, the others German "
                "ones; fixed by the data set, before any rendering"
            ),
            "trials": counts,
            "a_trial_is": "one recording, one per class: the spread is between digits",
            "speakers": "not balanced between the languages, not controlled",
            "correct_by_condition": {
                name: sum(
                    p == t
                    for p, t, c in zip(predicted, labels, conditions, strict=True)
                    if c == name
                )
                for name in CONDITIONS
            },
        },
        "training": {
            "result_file": f"references/shd/results/seed_{args.seed}.json",
            "seed": training["seed"],
            "test_accuracy": training["test"]["accuracy"],
            "kept_epoch": training["kept_epoch"],
        },
        "recordings": export["recordings"],
    }
    scene = Scene(
        title="English and German digits, same network",
        status="illustration",
        narrative="R2",
        conditions=list(CONDITIONS),
        bin_ms=BIN_MS,
        slowdown=SLOWDOWN,
        fps=FPS,
    )
    footer = (
        f"Spiking Heidelberg Digits (Cramer et al. 2022), one test recording per digit. "
        f"Network of references/shd/train_srnn.py, seed {args.seed}. No test between the panels."
    )
    result = render_all(
        network,
        recording,
        Design(conditions=conditions),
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
    print("audit: rates recounted from spikes for each condition, pass")
    for name in result.files.values():
        print(f"wrote {out / name}")
    if result.frames_sha256:
        print(f"{result.n_frames} frames, sha256 of frames: {result.frames_sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
