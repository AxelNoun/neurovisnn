"""Render reference network 3: its training (R5) and its answer to the two orders (R2).

Consumes: ``references/order/results/seed_<seed>.json`` and ``seed_<seed>.npz``
(written by ``train_order.py``, committed) and ``hparams.toml``.
Produces, in ``references/order/video/seed_<seed>_training/`` and
``seed_<seed>_orders/``: ``video.mp4``, stills, ``network.svg`` (not committed) and
``numbers.json`` (committed).
Working hypotheses: seed 0 was chosen before any result was seen; the recordings
of R2 are the first ``TRIALS`` test recordings of each order, whatever the network
answers to them. The conditions of R2 are the true orders, not the labels.

The network has no unit of time: one step is drawn as 1 ms. The spikes of R2 come
from the NumPy simulation of ``order_task.py``: PyTorch is not needed.

Not part of the installed package. Needs ``pip install -e ".[video]"``. Run from the
root of the repository:

    python references/order/make_videos.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from order_task import (
    FIRST_BACKGROUND,
    HERE,
    draw_recordings,
    load_hparams,
    predict,
    random_streams,
    simulate,
)

from neurovisnn.core.model import Design, Network, Population, Projection, Recording
from neurovisnn.core.pipeline import render_all
from neurovisnn.core.scene import Scene
from neurovisnn.modules.train.log import TrainingLog
from neurovisnn.modules.train.narrative import render_training

DT_MS = 1.0  # an abstract step; the pictures need a duration
FPS = 30
FRAMES_PER_EPOCH = 6
TRIALS = 200  # recordings of each order in R2
BIN_MS = 2.0
SLOWDOWN = 250.0
# Moved from 27 to 9 after the first rendering of seed 0 had been seen: the outputs answer to
# the first of the two events, and little is left to see once both have come.
STILL_AT_MS = 9.0
CONDITIONS = ("A then B", "B then A")
OUTPUTS = {"says_ab": 1, "says_ba": 0}  # output unit of each class: 1 means that A came first
SOURCE = "Made-up data (references/order), one abstract step drawn as 1 ms."


def build_network(weights: dict[str, np.ndarray]) -> Network:
    """The network as drawn: each output unit is a population of one cell."""
    n_in, n_hidden = weights["w_in"].shape
    populations = [
        Population("events", n_in, "stimulator", label="Events"),
        Population("hidden", n_hidden, label="Hidden"),
        Population("says_ab", 1, label="Says A then B"),
        Population("says_ba", 1, label="Says B then A"),
    ]
    projections = [
        Projection("events", "hidden", weight=float(np.abs(weights["w_in"]).mean())),
        *(
            Projection("hidden", name, weight=float(np.abs(weights["w_out"][:, unit]).mean()))
            for name, unit in OUTPUTS.items()
        ),
    ]
    return Network.build(populations, projections, name="order-of-two-events")


def training_video(network: Network, training: dict, out: Path, video: bool):
    entries = training["epochs"]
    n_valid = load_hparams()["data"]["n_valid"]
    log = TrainingLog(
        epochs=np.asarray([e["epoch"] for e in entries], dtype=int),
        dt_ms=DT_MS,
        spike_fraction={
            "hidden": np.asarray([e["valid_hidden_spike_fraction"] for e in entries], dtype=float)
        },
        scalars={
            "validation": np.asarray([e["valid_accuracy"] for e in entries], dtype=float),
            "training": np.asarray([e["train_accuracy_running"] for e in entries], dtype=float),
        },
        evaluated_on=f"{n_valid} validation recordings",
    )
    test = training["test"]
    return render_training(
        network,
        log,
        Scene(title="Learning which of two events came first", narrative="R5", fps=FPS),
        out,
        population="hidden",
        accuracies=("validation", "training"),
        frames_per_epoch=FRAMES_PER_EPOCH,
        footer=(
            f"{SOURCE} Seed {training['seed']}. Test accuracy {100 * test['accuracy']:.1f} %; "
            "no rule can exceed 85 % on average, 15 % of the labels being wrong."
        ),
        video=video,
        extra_numbers={"test": test},
    )


def answers_before_the_second_event(output: np.ndarray, recordings) -> dict[str, int]:
    """How many recordings get their first output spike before the second of A and B."""
    any_spike = output.any(axis=2)
    is_a_or_b = recordings.codes < FIRST_BACKGROUND
    second = np.where(is_a_or_b, recordings.times, -1).max(axis=1)
    answered = any_spike.any(axis=1)
    early = answered & (any_spike.argmax(axis=1) < second)
    return {
        "recordings": len(recordings),
        "with_an_output_spike": int(answered.sum()),
        "first_output_spike_before_the_second_event": int(early.sum()),
    }


def orders_video(network: Network, weights: dict, seed: int, out: Path, video: bool):
    hp = load_hparams()
    task = hp["task"]
    # The same draw as in train_order.py: these are its test recordings.
    test = draw_recordings(hp["data"]["n_test"], task, random_streams(seed)["test"])
    chosen = np.concatenate([np.flatnonzero(test.a_first == order)[:TRIALS] for order in (1, 0)])
    x = test.dense(task["n_steps"], task["n_codes"])
    hidden, output = simulate(weights, x, hp["network"])
    answers = answers_before_the_second_event(output, test)
    x, hidden, output = x[chosen], hidden[chosen], output[chosen]
    spikes = {"events": x, "hidden": hidden}
    spikes |= {name: output[:, :, [unit]] for name, unit in OUTPUTS.items()}
    found = predict(output) == test.a_first[chosen]
    names = [CONDITIONS[0]] * TRIALS + [CONDITIONS[1]] * TRIALS
    return render_all(
        network,
        Recording(DT_MS, spikes),
        Design(conditions=names),
        Scene(
            title="Same events, two orders",
            narrative="R2",
            conditions=list(CONDITIONS),
            bin_ms=BIN_MS,
            slowdown=SLOWDOWN,
            fps=FPS,
        ),
        out,
        footer=f"{SOURCE} Seed {seed}, {TRIALS} test recordings of each order.",
        video=video,
        still_at_ms=STILL_AT_MS,
        extra_numbers={
            "conditions": "the true order of A and B, not the label",
            "trials_per_condition": TRIALS,
            "all_test_recordings": answers,
            "order_found": {
                CONDITIONS[0]: int(found[:TRIALS].sum()),
                CONDITIONS[1]: int(found[TRIALS:].sum()),
            },
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=HERE / "video")
    parser.add_argument("--no-video", action="store_true", help="write the SVG and JSON only")
    args = parser.parse_args()
    files = [HERE / "results" / f"seed_{args.seed}{suffix}" for suffix in (".json", ".npz")]
    for path in files:
        if not path.is_file():
            print(f"missing: {path}")
            print("  write it with: python references/order/train_order.py")
            return 1
    training = json.loads(files[0].read_text(encoding="utf-8"))
    with np.load(files[1]) as stored:
        weights = {name: stored[name] for name in stored.files}
    network = build_network(weights)
    video = not args.no_video
    name = f"seed_{args.seed}"
    outputs = {
        args.output / f"{name}_training": lambda out: training_video(network, training, out, video),
        args.output / f"{name}_orders": lambda out: orders_video(
            network, weights, args.seed, out, video
        ),
    }
    for out, render in outputs.items():
        result = render(out)
        if result.audit_problems:
            print("AUDIT FAILED, nothing was rendered:")
            for problem in result.audit_problems:
                print(f"  - {problem}")
            return 1
        print(f"{out}: audit pass, frames {result.frames_sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
